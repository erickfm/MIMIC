"""drill/seeds.py: which random seed each frame of an online recording ran on.

The bug these guard (2026-12-09): Drill let the sim make up the seeds with one fixed rule. Slippi
3.20 hashes them, and older games' counters can jump ahead, so the sim drifted from those
recordings and "lost sync" (28 failures in one session).
"""
import random

import pytest

import seeds as S
from seeds import Seeds, fmix32, unfmix32

BASE = 0xDB58


def online(f, base=BASE, jump=0):
    return (((f + 123 + jump) << 16) | base) & 0xFFFFFFFF


def test_fmix32_matches_a_real_slippi_320_replay():
    # Game Start seed 0xdb58; the first two Frame Start seeds of that game (frames -123, -122)
    assert fmix32(0x0000DB58) == 0xE2AD899D
    assert fmix32(0x0001DB58) == 0x531E6C12


def test_unfmix32_is_the_inverse():
    rnd = random.Random(1)
    for x in [0, 1, 0xFFFFFFFF, 0x80000000] + [rnd.getrandbits(32) for _ in range(2000)]:
        assert unfmix32(fmix32(x)) == x
        assert fmix32(unfmix32(x)) == x


def test_frame_seeds_reads_frame_start_events(slp_file):
    p = slp_file([(-123, 5), (-122, 6), (-121, 0xFFFFFFFF)])
    assert S.frame_seeds(p) == {-123: 5, -122: 6, -121: 0xFFFFFFFF}


def test_frame_seeds_keeps_one_seed_per_rolled_back_frame(slp_file):
    p = slp_file([(-123, 5), (-122, 6), (-122, 6), (-121, 7), (-122, 6), (-121, 7)])
    assert S.frame_seeds(p) == {-123: 5, -122: 6, -121: 7}


def test_frame_seeds_refuses_other_files(tmp_path):
    p = tmp_path / "x.slp"
    p.write_bytes(b"not a replay at all")
    with pytest.raises(ValueError):
        S.frame_seeds(str(p))


def test_seeds_need_frames():
    with pytest.raises(ValueError):
        Seeds({})


def test_rule_online():
    s = Seeds({f: online(f) for f in range(-123, 500)})
    assert s.rule == "online" and s.plain
    assert (s.first, s.last) == (-123, 499)


def test_rule_jumps_is_not_plain():
    # the counter jumps ahead by 53 at frame 15 (as in a real 3.19 game), and again later
    rec = {f: online(f, jump=0 if f < 15 else 53 if f < 300 else 4256) for f in range(-123, 500)}
    s = Seeds(rec)
    assert s.rule == "jumps" and not s.plain


def test_rule_hashed_is_not_plain():
    s = Seeds({f: fmix32(online(f)) for f in range(-123, 500)})
    assert s.rule == "hashed" and not s.plain


def test_rule_hashed_with_a_jump():
    s = Seeds({f: fmix32(online(f, jump=0 if f < 40 else 9)) for f in range(-123, 500)})
    assert s.rule == "hashed" and not s.plain


def test_rule_other_for_a_free_running_rng():
    x, rec = 1234567, {}
    for f in range(-123, 300):      # Melee's own generator, as an offline game records it
        rec[f] = x
        x = (x * 214013 + 2531011) & 0xFFFFFFFF
    s = Seeds(rec)
    assert s.rule == "other" and not s.plain


def test_a_game_that_starts_late_is_not_plain():
    s = Seeds({f: online(f) for f in range(-100, 50)})
    assert not s.plain


def test_recorded_seed_wins():
    rec = {f: fmix32(online(f)) for f in range(-123, 100)}
    s = Seeds(rec)
    assert all(s(f) == rec[f] for f in rec)


@pytest.mark.parametrize("kind", ["online", "jumps", "hashed"])
def test_seeds_continue_the_rule_past_the_recording(kind):
    jump = lambda f: 77 if kind == "jumps" and f >= 10 else 0
    make = (lambda f: fmix32(online(f))) if kind == "hashed" else (lambda f: online(f, jump=jump(f)))
    s = Seeds({f: make(f) for f in range(-123, 200)})
    assert s.rule == kind
    for f in (200, 201, 450):
        assert s(f) == make(f)


def test_of_reads_a_file(slp_file):
    p = slp_file([(f, fmix32(online(f))) for f in range(-123, 0)])
    assert Seeds.of(p).rule == "hashed"


# ── which sim gets which game ────────────────────────────────────────────────────────────────

class FakeSim:
    def __init__(self, slp, **kw):
        self.slp, self.kw = slp, kw


@pytest.fixture
def fake_sim(monkeypatch):
    import rlvr.sim.melee_sim as M
    monkeypatch.setattr(M, "MeleeSim", FakeSim)
    def has(v):
        monkeypatch.setattr(M, "has_frame_seeds", lambda exe=None: v)
    return has


def test_open_sim_gives_recorded_seeds_to_a_new_sim(fake_sim):
    fake_sim(True)
    s = Seeds({f: fmix32(online(f)) for f in range(-123, 50)})
    sim, seed_of = S.open_sim("g.slp", s)
    assert sim.kw["frame_seeds"] is True and sim.kw["rng"] == "online"
    assert seed_of(-123) == s(-123) and seed_of(7) == s(7)


def test_open_sim_on_an_old_sim_runs_plain_games_on_its_own_rule(fake_sim):
    fake_sim(False)
    s = Seeds({f: online(f) for f in range(-123, 50)})
    sim, seed_of = S.open_sim("g.slp", s, iso="/x.iso")
    assert "frame_seeds" not in sim.kw and sim.kw["seed"] == online(-123) and sim.kw["iso"] == "/x.iso"
    assert seed_of(0) is None


@pytest.mark.parametrize("kind", ["hashed", "jumps"])
def test_open_sim_on_an_old_sim_refuses_games_its_rule_does_not_fit(fake_sim, kind):
    fake_sim(False)
    make = (lambda f: fmix32(online(f))) if kind == "hashed" else (lambda f: online(f, jump=5 if f > 0 else 0))
    with pytest.raises(RuntimeError) as e:
        S.open_sim("g.slp", Seeds({f: make(f) for f in range(-123, 50)}))
    assert str(e.value) == S.SIM_TOO_OLD


def test_sim_note(fake_sim, slp_file, monkeypatch, tmp_path):
    import rlvr.sim.melee_sim as M
    exe = tmp_path / "melee_linux"
    exe.write_bytes(b"x")
    monkeypatch.setattr(M, "DEFAULT_EXE", exe)
    monkeypatch.setattr(S, "_PLAIN", {})
    plain = slp_file([(f, online(f)) for f in range(-123, 20)], "plain.slp")
    hashed = slp_file([(f, fmix32(online(f))) for f in range(-123, 20)], "hashed.slp")
    fake_sim(False)
    assert S.sim_note() is None
    assert S.sim_note(plain) is None
    assert S.sim_note(hashed) == S.SIM_TOO_OLD
    fake_sim(True)
    assert S.sim_note(hashed) is None
    monkeypatch.setattr(M, "DEFAULT_EXE", tmp_path / "missing")
    assert S.sim_note() == S.NO_SIM and S.sim_note(plain) == S.NO_SIM


def test_sim_note_leaves_unreadable_files_to_the_request(fake_sim, tmp_path, monkeypatch):
    import rlvr.sim.melee_sim as M
    exe = tmp_path / "melee_linux"
    exe.write_bytes(b"x")
    monkeypatch.setattr(M, "DEFAULT_EXE", exe)
    monkeypatch.setattr(S, "_PLAIN", {})
    fake_sim(False)
    assert S.sim_note(str(tmp_path / "nope.slp")) is None


# ── what the player is told ──────────────────────────────────────────────────────────────────

def test_clock():
    assert S.clock(0) == "0:00" and S.clock(-50) == "0:00"
    assert S.clock(59) == "0:00" and S.clock(60) == "0:01" and S.clock(4395) == "1:13"


def test_lost_sync_names_where_the_replay_drifted_and_ended():
    m = S.lost_sync(4395, ended=4278, differs=1569)
    assert "0:26" in m and "frame 1569" in m and "1:11" in m and "before this moment" in m
    assert "Moments before 0:26 can still be played out." in m


def test_lost_sync_without_a_difference():
    assert "frame 300" in S.lost_sync(900, ended=300) and "frame 900" in S.lost_sync(900, ended=300)
    assert S.lost_sync(900) == "The simulator stopped before reaching this moment."


def test_lost_sync_with_a_difference_but_no_early_end():
    m = S.lost_sync(900, differs=120)
    assert "frame 120" in m and "ends" not in m


@pytest.mark.replays
def test_real_replays_classify(replay_set):
    for kind, rule in (("plain", "online"), ("plain2", "online"), ("hashed", "hashed"), ("jumps", "jumps")):
        if replay_set.get(kind):
            s = Seeds.of(replay_set[kind])
            assert s.rule == rule and s.first == -123 and s.plain == (rule == "online")
