"""rlvr/sim/melee_sim.py's Python side, against a stand-in for the game (fake_sim.py): the wire
format, per-frame seeds (added 2026-12-09 for Drill), and what happens when the sim process dies,
hangs or is an older build."""
import os, shutil, stat, struct, time
from pathlib import Path

import pytest

from rlvr.sim import melee_sim as M
from rlvr.sim.melee_sim import MeleeSim, Pad

FAKE = Path(__file__).with_name("fake_sim.py")


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Path of an executable copy of the stand-in, deep enough for MeleeSim's cwd (exe.parents[3])."""
    d = tmp_path / "root" / "build" / "port" / "linux"
    d.mkdir(parents=True)
    exe = d / "melee_linux"
    shutil.copy(FAKE, exe)
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    (tmp_path / "t.slp").write_bytes(b"")
    (tmp_path / "x.iso").write_bytes(b"")
    for k in ("FAKE_SIM_OLD", "FAKE_SIM_FRAMES", "FAKE_SIM_DIE_AT", "FAKE_SIM_HANG_AT"):
        monkeypatch.delenv(k, raising=False)

    def sim(**kw):
        return MeleeSim(tmp_path / "t.slp", exe=exe, iso=tmp_path / "x.iso", **kw)
    sim.exe = exe
    return sim


def seed_of(fr):
    return struct.unpack(">I", fr.events[0][1][4:8])[0]


def pads_of(fr):
    return fr.pre[(0, 0)][6:38]


def test_pad_pack_is_the_hosts_8_bytes():
    assert Pad().pack() == bytes(8)
    b = Pad(button=0x0120, stick_x=-128, stick_y=127, sub_x=-1, sub_y=1, trigger_l=255, trigger_r=140).pack()
    assert b == struct.pack("<HbbbbBB", 0x0120, -128, 127, -1, 1, 255, 140)


def test_reset_and_step_carry_the_pads(fake):
    sim = fake()
    fr = sim.reset(initial_pads=[Pad(button=1), Pad(), Pad(), Pad()])
    assert fr.index == -123 and pads_of(fr)[:2] == b"\x01\x00" and not sim.done
    fr = sim.step([Pad(), Pad(stick_x=80), Pad(), Pad()])
    assert fr.index == -122 and pads_of(fr)[8:16] == Pad(stick_x=80).pack()
    fr = sim.step(bytes(range(32)))          # raw bytes are sent as they are
    assert fr.index == -121 and pads_of(fr) == bytes(range(32))
    sim.close()
    assert sim.proc is None and sim.done


def test_without_frame_seeds_nothing_new_is_sent(fake):
    """Training's path: no flag on the command line, 32 bytes per frame."""
    sim = fake(rng="online", seed=7)
    fr = sim.reset()
    assert seed_of(fr) == 0
    assert seed_of(sim.step([Pad()] * 4)) == 0
    with pytest.raises(ValueError):
        sim.step([Pad()] * 4, seed=5)
    with pytest.raises(ValueError):
        sim.send(bytes(32), 5)
    sim.close()


def test_frame_seeds_reach_the_frame_they_are_sent_with(fake):
    sim = fake(rng="online", seed=7, frame_seeds=True)
    fr = sim.reset(seed=0xE2AD899D)
    assert (fr.index, seed_of(fr)) == (-123, 0xE2AD899D)
    fr = sim.step([Pad(button=0x0100)] * 4, 0x531E6C12)
    assert (fr.index, seed_of(fr)) == (-122, 0x531E6C12) and pads_of(fr)[:8] == Pad(button=0x0100).pack()
    fr = sim.step([Pad()] * 4)               # a frame without a seed still works
    assert (fr.index, seed_of(fr)) == (-121, 0)
    sim.send(bytes(32), 0xFFFFFFFF)
    assert seed_of(sim.recv()) == 0xFFFFFFFF
    sim.close()


def test_place_with_and_without_a_seed(fake):
    sim = fake(frame_seeds=True)
    sim.reset()
    fr = sim.place({1: (10.0, 20.0, -1.0, 55.0)}, [Pad(stick_y=-80)] * 4, seed=99)
    post = fr.post[(0, 0)]
    assert post[6] == 1 and seed_of(fr) == 99
    body = post[7:87]
    assert body[20] == 1 and body[0] == 0
    assert struct.unpack_from("<ffff", body, 24) == (10.0, 20.0, -1.0, 55.0)
    assert pads_of(fr)[:8] == Pad(stick_y=-80).pack()
    fr = sim.place({0: (0.0, 0.0, 1.0, 0.0)}, bytes(32))
    assert fr.post[(0, 0)][6] == 1 and seed_of(fr) == 0
    sim.close()


def test_the_match_ending_returns_none_and_sets_done(fake, monkeypatch):
    monkeypatch.setenv("FAKE_SIM_FRAMES", "3")
    sim = fake()
    assert sim.reset().index == -123
    assert sim.step(bytes(32)).index == -122
    assert sim.step(bytes(32)).index == -121
    assert sim.step(bytes(32)) is None and sim.done
    with pytest.raises(RuntimeError):
        sim.step(bytes(32))
    sim.close()


def test_a_sim_that_dies_raises_eof(fake, monkeypatch):
    monkeypatch.setenv("FAKE_SIM_DIE_AT", "-121")
    sim = fake()
    sim.reset()
    sim.step(bytes(32))
    with pytest.raises(EOFError, match="sim process exited"):
        sim.step(bytes(32))
    sim.close()


@pytest.mark.slow
def test_a_sim_that_hangs_raises_timeout(fake, monkeypatch):
    monkeypatch.setenv("FAKE_SIM_HANG_AT", "-122")
    sim = fake(timeout=0.5)
    sim.reset()
    t = time.time()
    with pytest.raises(TimeoutError, match="sim sent nothing"):
        sim.step(bytes(32))
    assert time.time() - t < 5
    pid = sim.proc.pid
    sim.close()                               # kills it
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_an_old_sim_exits_at_once_on_the_seeds_flag(fake, monkeypatch):
    """What a build from before 2026-12-09 does (measured on the real one: exit code 1)."""
    monkeypatch.setenv("FAKE_SIM_OLD", "1")
    sim = fake(frame_seeds=True)
    with pytest.raises(EOFError):
        sim.reset(seed=1)
    sim.close()
    sim = fake()                              # and it still runs the old way
    assert sim.reset().index == -123
    sim.close()


def test_has_frame_seeds_reads_the_build(tmp_path):
    new, old = tmp_path / "new", tmp_path / "old"
    new.write_bytes(b"\0junk\0--env-online-rng\0--env-frame-seeds\0more")
    old.write_bytes(b"\0junk\0--env-online-rng\0more")
    assert M.has_frame_seeds(new) is True
    assert M.has_frame_seeds(old) is False
    assert M.has_frame_seeds(tmp_path / "missing") is False
    time.sleep(0.01)
    old.write_bytes(new.read_bytes())         # rebuilt: seen without restarting
    os.utime(old, ns=(time.time_ns(), time.time_ns()))
    assert M.has_frame_seeds(old) is True


def test_the_stand_in_does_not_count_as_a_new_build():
    assert M.has_frame_seeds(FAKE) is False


def test_rng_names_are_checked(fake):
    with pytest.raises(ValueError):
        fake(rng="hashed")


def test_to_frames_splits_on_bookends():
    ev = [(0x3A, struct.pack(">iI", 5, 0)), (0x38, struct.pack(">i", 5) + b"\x01\x00rest"), (0x3C, b""),
          (0x3A, struct.pack(">iI", 6, 0)), (0x37, struct.pack(">i", 6) + b"\x00\x00rest")]
    a, b = M.to_frames(ev)
    assert (a.index, list(a.post), list(a.pre)) == (5, [(1, 0)], [])
    assert (b.index, list(b.pre)) == (6, [(0, 0)])


def test_parse_events_roundtrip():
    blob = bytes([0x3A]) + struct.pack("<I", 3) + b"abc" + bytes([0x38]) + struct.pack("<I", 0)
    assert M.parse_events(blob) == [(0x3A, b"abc"), (0x38, b"")]
