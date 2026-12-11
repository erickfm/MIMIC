"""drill/defender.py's script and drill/punish.py's option handling, without a sim."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import defender as Df   # noqa: E402
import punish           # noqa: E402
from rlvr.sim.melee_sim import Pad   # noqa: E402


def view(state, hitlag=0.0, hitstun=True, x=0.0, stocks=4):
    return Df.View(state, x, 0.0, 50.0, stocks, hitstun, True, hitlag)


def run(script, views, first=100):
    """The pads for frames first+1.. given the states at first..: [(frame, pad)]."""
    return [(first + i + 1, script.pad(first + i, v)) for i, v in enumerate(views)]


def test_di_is_held_through_hitlag_then_the_techs_direction():
    s = Df.Script(Pad, di="left", tech="right", press_at=110, land=112)
    views = [view(88, hitlag=h) for h in (5, 4, 3, 2, 1)] + [view(88)] * 6 + [view(200)]
    pads = dict(run(s, views))
    assert [pads[f].stick_x for f in (101, 102, 103, 104, 105)] == [-127] * 5      # DI through the hitlag
    assert all(pads[f].stick_x == 127 for f in range(106, 113))                     # then the tech's side, held
    assert [f for f, p in pads.items() if p.button & Df.L_BUTTON] == [110]
    assert pads[110].trigger_l == 255 and not s.done


def test_raw_di_and_in_place_tech_is_neutral_at_landing():
    s = Df.Script(Pad, di=(40, -90), tech="in place", press_at=104, land=105)
    pads = dict(run(s, [view(88, hitlag=3)] + [view(88, hitlag=2)] * 4))
    assert (pads[101].stick_x, pads[101].stick_y) == (40, -90)
    assert (pads[105].stick_x, pads[105].stick_y) == (0, 0)       # the landing frame's pad: no direction
    assert pads[104].button & Df.L_BUTTON


@pytest.mark.parametrize("views, why", [
    ([view(88, hitlag=1), view(88), view(199), view(199), view(14, hitstun=False)], "up"),
    ([view(88, hitlag=1), view(88), view(88, hitlag=4)], "hit again"),
    ([view(88, hitlag=1), view(88), view(29, hitstun=False)], "no floor"),
    ([view(88, hitlag=1), view(88), view(183), view(184)], "lying: the getup is not scripted"),
    ([view(88, hitlag=1), view(4, stocks=3)], "died"),
])
def test_the_script_hands_over(views, why):
    s = Df.Script(Pad, di="none", tech="in place", press_at=None)
    pads = run(s, views)
    assert s.done and s.why == why
    assert pads[-1][1] == Pad()          # the last word is a neutral pad


def test_di_only_is_over_once_the_di_is_read():
    s = Df.Script(Pad, di="right", di_only=True)
    pads = run(s, [view(88, hitlag=2), view(88, hitlag=1), view(88)])
    assert [p.stick_x for _, p in pads] == [127, 127, 0] and s.why == "launched"


def test_getup_inputs_after_a_missed_tech():
    for getup, want in (("stand", (0, 127, 0)), ("left", (-127, 0, 0)), ("attack", (0, 0, Df.A_BUTTON))):
        s = Df.Script(Pad, tech="miss", getup=getup)
        pads = run(s, [view(88, hitlag=1), view(88), view(183), view(184), view(184)])
        p = pads[-1][1]
        assert (p.stick_x, p.stick_y, p.button) == want and not s.done


def test_outcome_reads_the_floor_option():
    v = {f: view(88) for f in range(100, 110)}
    v.update({f: view(200, x=float(f - 110)) for f in range(110, 150)})
    assert Df.outcome(v, 100)["what"] == "right" and Df.outcome(v, 100)["floor"] == 110
    v = {f: view(88) for f in range(100, 110)}
    v.update({f: view(183) for f in range(110, 136)})
    v.update({f: view(184) for f in range(136, 140)})
    v.update({f: view(188, x=float(136 - f)) for f in range(140, 170)})
    got = Df.outcome(v, 100)
    assert got["what"] == "miss" and got["getup"] == "left" and got["getup_frame"] == 140
    v = {100: view(88, hitlag=3), 101: view(88), 102: view(29, hitstun=False)}
    assert Df.outcome(v, 100)["what"] == "no floor"


def test_in_and_away_follow_where_the_attacker_stood():
    assert punish._side("away", 10.0) == "right" and punish._side("away", -10.0) == "left"
    assert punish._side("in", 10.0) == "left" and punish._side("left", 10.0) == "left"


def test_spec_refuses_unknown_options_and_hits(monkeypatch):
    move = dict(name="shine", script_start=500, attacker_free=520, dx=-8.0, di=[0.5, -0.25])
    monkeypatch.setattr(punish, "punishes", lambda g, port: dict(conversions=[dict(by="me", moves=[move])]))
    g = dict(id="g", path="x.slp")
    with pytest.raises(ValueError):
        punish.spec(g, 0, 1, 500, di="sideways")
    with pytest.raises(ValueError, match="hits"):
        punish.spec(g, 0, 1, 501)
    d, moment = punish.spec(g, 0, 1, 500, di="recorded", tech="bot")
    assert moment == 519 and d["di_only"] and d["di"] == [64, -32] and d["press_at"] is None
    d, _ = punish.spec(g, 0, 1, 500, di="away", tech="bot")
    assert d["di"] == "left"
    # an option the sim says can't happen comes back as a sentence
    import defender
    monkeypatch.setattr(defender, "find_press", lambda *a, **k: dict(ok=False, why="locked out", press_at=None, land=530, got={}))
    with pytest.raises(ValueError, match="pressed shield"):
        punish.spec(g, 0, 1, 500, di="none", tech="in place")
    punish._press.clear()
    monkeypatch.setattr(defender, "find_press", lambda *a, **k: dict(ok=True, why=None, press_at=527, land=530, got={}))
    d, _ = punish.spec(g, 0, 1, 500, di="none", tech="in", getup="stand")
    assert d["tech"] == "right" and d["press_at"] == 527 and d["land"] == 530 and d["getup"] is None
    punish._press.clear()
