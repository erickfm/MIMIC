"""drill/live.py and drill/branch.py pieces that need no sim: the prefix the page loads, session
state, the lab's settle step, controller one-hot indices."""
import struct
import threading

import numpy as np
import pytest

import branch
from live import LiveSession


class W:
    raw = bytearray(b"\x35\x04event-bytes")


class Cur:
    index = 100


def session(**kw):
    s = LiveSession(None, "g.slp", (0, "FOX"), (1, "FALCO"), 200, 40, "/bots/falco", "/pol/fox", None, **kw)
    s.writer, s.cur = W(), Cur()
    return s


def test_two_attempts_at_the_same_moment_never_load_as_the_same_file():
    """The viewer keeps parsed replays by a hash of their bytes (length, samples, the last 256) and
    grows the kept one as live frames arrive. Identical prefixes (Again; practice reps 3+) were
    taken for the previous attempt: no "loaded", and the old attempt's frames (2026-12-09)."""
    a, b = session(), session()
    pa, pb = a._slp_bytes(), b._slp_bytes()
    assert pa != pb and pa[-256:] != pb[-256:]
    assert a.id != b.id and a.id.encode() in pa[-256:] and b.id.encode() in pb[-256:]


def test_prefix_is_a_slp_with_the_events_and_metadata():
    p = session()._slp_bytes()
    assert p.startswith(b"{U\x03raw[$U#l" + struct.pack(">I", len(W.raw)) + bytes(W.raw))
    assert p.endswith(b"}}") and b"U\x08metadata{" in p
    assert b"U\x09lastFramel" + struct.pack(">i", 99) in p and b"mimic-coach" in p


def test_session_frames():
    s = session(lead=20, after=180)
    assert (s.start, s.moment, s.end) == (180, 200, 420)
    st = s.status()
    assert st["state"] == "preparing" and st["start"] == 180 and st["bot"] == "falco" and st["max_speed"] == 1.0
    lab = session(place=(500, {0: (0, 0, 1, 0)}, {}))
    assert lab.start == 500


def test_go_clamps_speed_to_what_the_bot_keeps_up_with():
    s = session()
    s.max_speed = 0.75
    s.go(1.0)
    assert s.speed == 0.75 and s._go.is_set()
    s.go(0.5)
    assert s.speed == 0.5
    s.go(0.0)
    assert s.speed == 0.1


def test_a_tap_between_frames_is_latched():
    from live import pad_from_json
    s = session()
    s.set_pad(pad_from_json(dict(buttons=["a"])))
    s.set_pad(pad_from_json(dict(buttons=[])))
    assert s.pad.button == 0 and s.latch == 0x0100


def test_listeners_get_the_state_and_changes():
    s = session()
    q = s.listen()
    assert q.get_nowait()[0] == "s"
    s._set("ready")
    kind, data = q.get_nowait()
    assert kind == "s" and data["state"] == "ready"
    s._emit("f", b"xyz")
    assert q.get_nowait() == ("f", b"xyz")


def test_a_stream_that_opens_late_still_gets_every_frame():
    """The page opens its stream and asks to start in one go; the listener is registered after the
    stream's headers went out. In 9 of 10 headless-Chromium runs the first frame was missed, which
    left a hole in the viewer's frames (2026-12-09)."""
    s = session()
    s._emit("f", b"frame-0")
    s._emit("f", b"frame-1")
    s._set("live")
    q = s.listen()
    s._emit("f", b"frame-2")
    got = [q.get_nowait() for _ in range(4)]
    assert [g[1] for g in got if g[0] == "f"] == [b"frame-0", b"frame-1", b"frame-2"]
    assert got[2][0] == "s" and got[2][1]["state"] == "live" and q.empty()


def test_a_stream_opened_after_the_end_gets_the_frames_and_then_the_end():
    s = session()
    s._emit("f", b"a")
    s._set("done")
    q = s.listen()
    assert q.get_nowait() == ("f", b"a") and q.get_nowait()[1]["state"] == "done"


def test_listen_while_frames_are_being_sent_misses_none_and_repeats_none():
    s = session()
    n, out = 3000, []
    t = threading.Thread(target=lambda: [s._emit("f", i) for i in range(n)])
    t.start()
    qs = []
    while t.is_alive():
        qs.append(s.listen())
    t.join()
    qs.append(s.listen())
    for q in qs:
        got = []
        while not q.empty():
            k, d = q.get_nowait()
            if k == "f":
                got.append(d)
        assert got == list(range(n))


def test_run_does_nothing_after_a_stopped_prepare():
    s = session()
    s.state = "stopped"
    q = s.listen()
    q.get_nowait()
    s.run()                                    # returns at once: no wait for go(), no new state
    assert s.state == "stopped" and q.empty()


def test_stop_before_go_ends_in_stopped():
    s = session()
    s.state = "ready"
    t = threading.Thread(target=s.run)
    t.start()
    s.stop()
    t.join(5)
    assert not t.is_alive() and s.state == "stopped" and s.error is None


def test_finish_scores_the_stretch_and_names_the_move(tmp_path):
    import melee
    A = melee.Action
    s = session()
    s.stretch = 2
    s.out_dir = None
    # (percent, stocks) of me (port 0) and the opponent (port 1), frame by frame
    snaps = [{0: (0.0, 4), 1: (10.0, 4)}, {0: (0.0, 4), 1: (22.0, 4)}, {0: (5.0, 4), 1: (22.0, 4)},
             {0: (5.0, 4), 1: (40.0, 4)}]
    trace = [(A.STANDING.value, 0.0, A.STANDING.value, 30.0)] * 2 + [(A.GRAB.value, 0.0, A.STANDING.value, 30.0)] * 2
    s._finish(snaps, None, trace)
    r = s.result
    assert s.state == "done" and r["realized"] == 7.0          # +12 dealt, -5 taken inside the stretch
    assert (r["dealt"], r["taken"]) == (30.0, 5.0)             # the whole attempt
    assert r["complete"] is True and r["expected"] is None and r["frames"] == 4
    assert r["label"] == "grab" and r["move"] == "grab" and r["slp"] is None


def test_finish_of_a_cut_short_attempt_is_marked_incomplete():
    s = session()
    s.stretch = 30
    s._finish([{0: (0.0, 4), 1: (0.0, 4)}, {0: (0.0, 3), 1: (0.0, 4)}], None, [])
    assert s.result["complete"] is False and s.result["realized"] == -40.0 and s.result["label"] is None


# ── branch.py ────────────────────────────────────────────────────────────────────────────────

def test_ctrl_indices_reads_the_four_heads():
    v = np.zeros(56)
    v[5] = 1          # main stick (0..36)
    v[37 + 3] = 1     # c stick (37..45)
    v[46 + 4] = 1     # buttons (46..52)
    v[53 + 2] = 1     # shoulder (53..55)
    assert branch.ctrl_indices(v) == [5, 3, 2, 4]            # main, c, shoulder, button


class Fr:
    def __init__(self, post):
        self.post = post


def post(state, airborne=0):
    p = bytearray(0x40)
    struct.pack_into(">H", p, 7, state)
    p[0x2E] = airborne
    return bytes(p)


def pads(wire):
    return [struct.unpack_from("<Hbbbbbb", wire, 8 * q) for q in range(4)]


def test_settle_wire_presses_what_gets_each_fighter_into_its_state():
    w = pads(branch.settle_wire(None, {0: "crouch", 1: "shield"}))
    assert w[0][2] == -80                      # hold down
    assert w[1] == (0, 0, 0, 0, 0, 0, 0)       # not grounded yet (no frame): no R (it would air dodge)
    fr = Fr({(0, 0): post(14), (1, 0): post(14, airborne=0)})
    w = pads(branch.settle_wire(fr, {0: "stand", 1: "shield"}))
    assert w[0] == (0, 0, 0, 0, 0, 0, 0)
    assert w[1][0] == 0x0020 and w[1][6] == -1                 # R held (255 as a signed byte)
    fr = Fr({(1, 0): post(29, airborne=1)})
    assert pads(branch.settle_wire(fr, {1: "shield"}))[1] == (0, 0, 0, 0, 0, 0, 0)


def test_is_settled():
    fr = Fr({(0, 0): post(40), (1, 0): post(179)})
    assert branch.is_settled(fr, {0: "crouch", 1: "shield"})
    assert not branch.is_settled(fr, {0: "stand"})
    assert branch.is_settled(fr, {0: "air"})                   # "air": as placed, nothing to wait for
    assert not branch.is_settled(Fr({}), {0: "stand"})
    assert branch.is_settled(fr, {})


def test_brancher_run_closes_its_sims_when_the_run_fails(monkeypatch):
    b = branch.Brancher("cpu")
    closed = []

    class Sim:
        def close(self):
            closed.append(1)

    def boom(*a, **kw):
        b._sims = [Sim(), Sim()]
        raise RuntimeError("prefix failed")
    monkeypatch.setattr(b, "_run", boom)
    with pytest.raises(RuntimeError):
        b.run("g.slp", 10, 2, 5, {})
    assert len(closed) == 2 and b._sims == [] and not b.lock.locked()
