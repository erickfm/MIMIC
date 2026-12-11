"""drill/defender.py (the practice opponent's policy, the verdict, when a rep ends), drill/punish.py's
option handling and drill/practice.py's index, without a sim."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import defender as Df   # noqa: E402
import practice         # noqa: E402
import punish           # noqa: E402
from rlvr.sim.melee_sim import Pad   # noqa: E402

WAIT, TUMBLE, DMG, BOUND, LYING, TECH, TECH_F = 14, 38, 87, 183, 184, 199, 200


def view(state, hitlag=0.0, hitstun=False, x=0.0, y=0.0, pct=50.0, stocks=4, facing=1.0):
    return Df.View(state, x, y, facing, pct, stocks, 1.0, 0, 0x02 if hitstun else 0, True, hitlag)


def run(d, views, att=None, first=100):
    """[(pad or None, tech byte)] for the frames after each view."""
    att = att or view(WAIT, x=20.0)
    return [d.step(first + i, v, att) for i, v in enumerate(views)]


def test_di_is_held_on_every_hit_and_named():
    d = Df.Defender(Pad, di="away", tech="in place", getup="stand")
    hit = [view(DMG, hitlag=3.0, hitstun=True)] * 3
    out = run(d, hit + [view(DMG, hitstun=True)] * 2 + hit)
    assert [p.stick_x for p, _ in out[:3]] == [-127] * 3          # the attacker stands to the right
    assert out[3][0].stick_x == 0 and out[3][0].button == 0       # hitstun: nothing held
    assert [p.stick_x for p, _ in out[5:]] == [-127] * 3
    assert [e["choice"] for e in d.events] == ["away", "away"] and d.hits == 2


def test_the_first_hit_takes_the_recorded_stick_then_a_mix():
    d = Df.Defender(Pad, di="recorded", first_di=(40, -90), seed=1)
    hit = [view(DMG, hitlag=3.0, hitstun=True)]
    out = run(d, hit + [view(WAIT)] + hit)
    assert (out[0][0].stick_x, out[0][0].stick_y) == (40, -90)
    assert d.events[0]["choice"] == "as it happened" and d.events[1]["choice"] in Df.MIX_DI


def test_bot_di_leaves_the_pad_alone():
    d = Df.Defender(Pad, di="bot", tech="bot", getup="bot", air="bot")
    out = run(d, [view(DMG, hitlag=2.0, hitstun=True), view(DMG), view(TUMBLE), view(LYING)])
    assert [p for p, _ in out] == [None, None, None, None] and {t for _, t in out} == {0}


@pytest.mark.parametrize("tech,att_x,facing,byte", [
    ("in place", 20, 1, 1), ("miss", 20, 1, 4),
    ("in", 20, 1, 2), ("in", 20, -1, 3), ("away", 20, 1, 3), ("away", -20, 1, 2), ("left", 20, 1, 3), ("right", 20, -1, 3),
])
def test_the_tech_byte_follows_the_attacker_and_the_facing(tech, att_x, facing, byte):
    d = Df.Defender(Pad, tech=tech)
    assert d.tech_byte(view(TUMBLE, facing=facing), view(WAIT, x=att_x)) == byte


def test_falling_until_the_floor_only_after_a_hit_and_on_stage():
    d = Df.Defender(Pad, di="none", tech="miss", getup="stand", air="fall", edge=60.0)
    assert run(d, [view(TUMBLE)])[0][0] is None                     # not hit yet: the bot's
    run(d, [view(DMG, hitlag=2.0, hitstun=True)])
    assert run(d, [view(TUMBLE)])[0][0] is not None                 # hit: keeps falling
    assert run(d, [view(TUMBLE, x=80.0)])[0][0] is None             # past the ledge: the bot recovers
    d2 = Df.Defender(Pad, di="none", air="bot")
    run(d2, [view(DMG, hitlag=2.0, hitstun=True)])
    assert run(d2, [view(DMG, hitstun=True)])[0][0] is not None     # still in hitstun
    assert run(d2, [view(TUMBLE)])[0][0] is None                    # out of it: the bot acts


@pytest.mark.parametrize("getup,check", [
    ("stand", lambda p: p.stick_y == 127), ("attack", lambda p: p.button & 0x0100),
    ("in", lambda p: p.stick_x == 127), ("away", lambda p: p.stick_x == -127),
])
def test_getup_inputs_after_a_missed_tech(getup, check):
    d = Df.Defender(Pad, di="none", tech="miss", getup=getup)
    out = run(d, [view(DMG, hitlag=2.0, hitstun=True), view(TUMBLE), view(BOUND), view(LYING)])
    assert out[2][0].button == 0 and out[2][0].stick_x == 0 and check(out[3][0])
    assert [e["choice"] for e in d.events if e["what"] == "tech"] == ["miss"]


def test_floor_events_are_named_and_rolls_get_a_side():
    d = Df.Defender(Pad, di="none", tech="in", getup="stand")
    att = view(WAIT, x=30.0)
    run(d, [view(DMG, hitlag=2.0, hitstun=True), view(TUMBLE), view(TECH_F, x=0.0), view(TECH_F, x=10.0), view(WAIT, x=12.0)], att)
    assert [e["choice"] for e in d.events if e["what"] == "tech"] == ["tech in"]
    d = Df.Defender(Pad, di="none", tech="in place")
    run(d, [view(DMG, hitlag=2.0, hitstun=True), view(TECH)])
    assert d.events[-1] == dict(frame=101, what="tech", choice="tech in place")


def test_mix_draws_new_choices_for_a_new_knockdown():
    seen = set()
    for seed in range(40):
        d = Df.Defender(Pad, tech="mix", getup="mix", seed=seed)
        seen.add(d._tech)
        assert d._tech in Df.MIX_TECH and d._getup in Df.MIX_GETUP
    assert seen == set(Df.MIX_TECH)
    d = Df.Defender(Pad, tech="real", weights=dict(tech={"away": 5}), seed=0)
    assert d._tech == "away"


def test_unknown_options_are_refused():
    with pytest.raises(ValueError):
        Df.Defender(Pad, di="sideways")
    with pytest.raises(ValueError):
        Df.Defender(Pad, tech="maybe")


# ── the verdict and the end of a rep ──

def trace(opp, me=None):
    t = Df.Trace()
    for i, o in enumerate(opp):
        t.add(100 + i, (me or [view(WAIT)] * len(opp))[i], o)
    return t


def test_verdict_punished_late_missed_got_hit():
    stun = [view(DMG, hitstun=True, pct=50)] * 5
    hit = [view(DMG, hitstun=True, hitlag=3.0, pct=62)]
    assert Df.verdict(trace(stun + hit + stun))["verdict"] == "punished"
    r = Df.verdict(trace(stun + [view(WAIT, pct=50)] * 4 + hit))
    assert r["verdict"] == "late" and r["hit_after"] == 9 and r["hits"] == 1 and r["true_hits"] == 0 and r["damage"] == 12.0
    assert Df.verdict(trace(stun + [view(WAIT, pct=50)] * 30))["verdict"] == "missed"
    me = [view(WAIT, pct=10)] * 3 + [view(DMG, pct=20)] * 3
    assert Df.verdict(trace(stun + [view(WAIT, pct=50)], me))["verdict"] == "got hit"


def test_a_hit_on_the_floor_or_in_a_tech_is_a_punish_even_after_free_tumble_frames():
    air = [view(DMG, hitstun=True, pct=50)] * 3 + [view(TUMBLE, pct=50)] * 6     # tumble: able to act
    hit = [view(DMG, hitstun=True, hitlag=3.0, pct=60)]
    assert Df.verdict(trace(air + [view(TECH, pct=50)] * 20 + hit))["verdict"] == "punished"
    assert Df.verdict(trace(air + [view(BOUND, pct=50)] * 5 + [view(LYING, pct=50)] * 10 + hit))["verdict"] == "punished"
    assert Df.verdict(trace(air + [view(TECH, pct=50)] * 20 + [view(WAIT, pct=50)] * 3 + hit))["verdict"] == "late"
    assert Df.verdict(trace(air + hit))["verdict"] == "late"                      # hit in the air after they could act


def test_verdict_counts_kills_and_chains():
    stun = [view(DMG, hitstun=True, pct=50)] * 4
    r = Df.verdict(trace(stun + [view(DMG, hitstun=True, hitlag=2.0, pct=60)] + [view(DMG, hitstun=True, pct=60)] * 3
                         + [view(DMG, hitstun=True, hitlag=2.0, pct=75)] + [view(4, pct=75, stocks=4), view(12, pct=0, stocks=3)]))
    assert r["hits"] == 2 and r["true_hits"] == 2 and r["damage"] == 25.0 and r["kill"]


def test_the_rep_ends_after_they_get_away_a_kill_or_the_player_is_hit():
    e = Df.Ender(away=10)
    me = view(WAIT)
    assert not any(e.step(me, view(DMG, hitstun=True)) for _ in range(50))        # still being hit: no end
    steps = [e.step(me, view(WAIT)) for _ in range(10)]
    assert steps == [False] * 9 + [True] and e.why == "escaped"
    e = Df.Ender(after_kill=5)
    e.step(me, view(DMG, stocks=4))
    assert [e.step(me, view(4, stocks=4)) for _ in range(6)] == [False] * 5 + [True] and e.why == "kill"
    e = Df.Ender(after_hit=3)
    e.step(view(WAIT, pct=10), view(DMG, hitstun=True))
    assert [e.step(view(DMG, pct=20), view(DMG, hitstun=True)) for _ in range(4)] == [False] * 3 + [True] and e.why == "you were hit"


# ── punish.spec ──

GAME = dict(id="g", path="/nope.slp")


def fake_punishes(monkeypatch, **more):
    moves = [dict(name="down air", script_start=500, attacker_free=520, di=(0.5, -1.0), dx=10.0, victim_pct=40.0, floor="missed tech"),
             dict(name="shine", script_start=700, attacker_free=706, di=(0.0, 0.0), dx=-4.0, victim_pct=12.0)]
    r = dict(edge=68.4, conversions=[dict(by="me", moves=moves), dict(by="opp", moves=[dict(name="jab", script_start=900)])],
             openings=[dict(start=1200, move="roll in", pct=33.0, free_at=1210)], **more)
    monkeypatch.setattr(punish, "punishes", lambda game, port: r)
    import rlvr.sim.melee_sim as ms
    monkeypatch.setattr(ms, "has_tech_option", lambda exe=None: True)


def test_spec_names_the_kind_the_takeover_and_the_defaults(monkeypatch):
    fake_punishes(monkeypatch)
    d, moment = punish.spec(GAME, 0, 1, 500)
    assert moment == 519 and d["kind"] == "techchase" and d["air"] == "fall" and d["first_di"] == [64, -127]
    assert (d["di"], d["tech"], d["getup"], d["edge"], d["move"]) == ("recorded", "mix", "mix", 68.4, "down air")
    d, moment = punish.spec(GAME, 0, 1, 700, di="in", tech="away", getup="attack")
    assert moment == 705 and d["kind"] == "followup" and d["air"] == "bot" and d["tech"] == "away"
    d, moment = punish.spec(GAME, 0, 1, 1200, air="fall")
    assert moment == 1209 and d["kind"] == "missed" and d["first_di"] is None and d["air"] == "fall"


def test_spec_refuses_unknown_options_other_hits_and_an_old_sim(monkeypatch):
    fake_punishes(monkeypatch)
    for kw in (dict(di="sideways"), dict(tech="maybe"), dict(getup="hop"), dict(air="float")):
        with pytest.raises(ValueError, match="Unknown"):
            punish.spec(GAME, 0, 1, 500, **kw)
    for start in (501, 900):                      # not a hit, the opponent's hit
        with pytest.raises(ValueError, match="isn't one of your hits"):
            punish.spec(GAME, 0, 1, start)
    import rlvr.sim.melee_sim as ms
    monkeypatch.setattr(ms, "has_tech_option", lambda exe=None: False)
    with pytest.raises(ValueError, match="simulator"):
        punish.spec(GAME, 0, 1, 500)


# ── practice.py ──

def conv(moves, did_kill=False):
    return dict(by="me", laser_only=False, did_kill=did_kill, moves=moves)


def test_situations_from_conversions():
    mv = lambda **kw: dict(dict(name="down air", script_start=100, attacker_free=110, escape=130, damage=10.0, victim_pct=20.0, frame=100), **kw)
    r = dict(conversions=[
        conv([mv(floor="tech roll", floor_dir="away", floor_end=160), mv(script_start=150, frame=150, next_true=True), mv(script_start=200, frame=200)]),
        conv([mv(script_start=300, floor="missed tech", getup="getup roll", getup_dir="in", floor_end=340), mv(script_start=360, frame=360)], did_kill=True),
        conv([mv(script_start=400, escape=405, attacker_free=420)]),                      # they were free first
        conv([mv(script_start=500, name="laser")]),
        dict(by="opp", laser_only=False, did_kill=False, moves=[mv(script_start=600)]),
    ])
    got = {(i["start"], i["kind"], i["out"], i["their"]) for i in practice.from_conversions(r)}
    assert got == {(100, "techchase", "punished", "tech away"), (150, "followup", "punished", None), (200, "followup", "none", None),
                   (300, "techchase", "late", "no tech, roll in")}
    assert next(i for i in practice.from_conversions(r) if i["start"] == 100)["dmg"] == 20.0


def index_with(tmp_path, rows):
    ix = practice.Index(tmp_path)
    ix.rows = {r["path"]: r for r in rows}
    ix.wanted, ix.looked = len(rows), True
    return ix


def item(start, kind="techchase", out="none", move="down air", their="tech away", **kw):
    return dict(dict(start=start, kind=kind, move=move, pct=30.0, out=out, their=their, dmg=0.0), **kw)


def test_stats_deck_weights_and_the_practice_log(tmp_path):
    rows = [dict(path=f"/g{k}.slp", key="k", me="FALCO", opp="FOX" if k % 2 else "MARTH", stage="Battlefield", date="2026-12-01", last=9000,
                 items=[item(200 + n, out="punished" if n % 4 == 0 else "none", their=("tech away", "tech in place", "no tech, get up")[n % 3])
                        for n in range(20)] + [item(5000, kind="missed", move="roll in", their=None)])
            for k in range(4)]
    ix = index_with(tmp_path, rows)
    s = ix.stats()
    tc = next(k for k in s["kinds"] if k["kind"] == "techchase")
    assert s["ready"] and tc["total"] == 80 and tc["punished"] == 20 and tc["rate"] == 0.25
    assert {o["char"]: o["total"] for o in tc["by_opp"]} == {"FOX": 40, "MARTH": 40} and tc["by_move"][0]["move"] == "down air"
    assert {t["their"] for t in tc["by_their"]} == {"tech away", "tech in place", "no tech, get up"}
    gid = lambda path: path.strip("/").split(".")[0]
    d = ix.deck(gid, kind="techchase", opp="FOX", n=10, seed=1)
    assert d["total"] == 30 and len(d["items"]) == 10 and all(i["opp"] == "FOX" and i["original"]["outcome"] == "none" for i in d["items"])
    assert d["items"][0]["air"] == "fall" and d["items"][0]["id"] == f"{d['items'][0]['game']}:{d['items'][0]['start']}"
    assert ix.deck(gid, kind="techchase", only="all", n=500)["total"] == 80
    assert ix.deck(gid, kind="missed", n=5)["items"][0]["air"] == "bot"
    assert ix.deck(lambda p: None, kind="techchase")["items"] == []                # games no longer in the library
    assert ix.deck(gid, kind="techchase", usable=lambda p: p == "/g1.slp", n=50)["items"][0]["game"] == "g1"
    w = ix.weights("FOX")
    assert set(w["tech"]) == {"away", "in place", "miss"} and w["getup"] == {}     # too few getups to go by
    ix.log(dict(kind="techchase", verdict="punished"))
    ix.log(dict(kind="techchase", verdict="late"))
    assert practice.Index(tmp_path).practice()["by_kind"]["techchase"] == dict(reps=2, punished=1, rate=0.5)
    assert json.loads((tmp_path / "train" / "reps.jsonl").read_text().splitlines()[0])["verdict"] == "punished"


def test_grades_put_real_drops_first_and_steer_what_is_graded_next(tmp_path):
    moves = ("up tilt", "back air", "shine")
    rows = [dict(path=f"/g{k}.slp", key="k", me="FALCO", opp="FOX", stage="Battlefield", date=f"2026-12-{10 + k:02d}", last=9000,
                 items=[item(200 + 10 * n, kind="followup", move=moves[n % 3], their=None, out="punished" if n == 0 else "none") for n in range(9)])
            for k in range(4)]
    ix = index_with(tmp_path, rows)
    gid = lambda path: path.strip("/").split(".")[0]
    r, it = ix.next_ungraded()
    assert r["path"] == "/g3.slp" and it["out"] == "none", "newest game first, never one the player punished"
    assert ix.next_ungraded(usable=lambda p: p != "/g3.slp")[0]["path"] == "/g2.slp"
    good = dict(p=7, n=8, hit=8, dmg=20.0, hits=2.0, kills=0, first=12, label="up tilt")
    for k in (3, 2):
        ix.set_grade(f"/g{k}.slp", 230, good)                      # up tilt: a real drop, twice
        ix.set_grade(f"/g{k}.slp", 210, dict(good, p=0, first=None, label=None))   # back air: nothing there, twice
    assert ix.next_ungraded()[1]["move"] == "up tilt", "the move that has been a real drop is looked at first"
    ix.set_grade("/g3.slp", 220, dict(error="lost sync"))
    d = ix.deck(gid, kind="followup", n=100, seed=0)
    assert d["real"] == 2 and [i["master"]["p"] for i in d["items"][:2]] == [7, 7] and d["items"][2]["master"] is None
    starts = {(i["game"], i["start"]) for i in d["items"]}
    assert ("g3", 210) not in starts and ("g3", 220) not in starts, "rarely punished by the master, or ungradable: left out"
    for r in ix.rows.values():                     # the same situations as tech chases: the master's low rate is no proof there
        for i in r["items"]:
            i["kind"] = "techchase"
    d = ix.deck(gid, kind="techchase", n=100, seed=0)
    assert [i["master"]["p"] for i in d["items"][:2]] == [7, 7] and ("g3", 210) in {(i["game"], i["start"]) for i in d["items"]}
    assert d["items"][-1]["master"] is not None and d["items"][-1]["master"]["p"] == 0, "rarely punished ones come last"
    for r in ix.rows.values():
        for i in r["items"]:
            i["kind"] = "followup"
    assert len(ix.deck(gid, kind="followup", only="all", n=100)["items"]) == 36
    st = next(k for k in ix.stats()["kinds"] if k["kind"] == "followup")
    assert (st["graded"], st["real"], st["grading"]) == (5, 2, True)
    assert practice.Index(tmp_path).grades["/g3.slp|230"]["p"] == 7, "grades are kept on disk"


def test_a_roll_cut_short_is_named_by_how_far_it_got():
    d = Df.Defender(Pad, di="none", tech="away")
    run(d, [view(DMG, hitlag=2.0, hitstun=True), view(TECH_F, x=0.0), view(TECH_F, x=-6.0)], view(WAIT, x=30.0))
    assert d.events[-1]["choice"] == "tech roll"
    d.settle(view(TECH_F, x=-6.0))
    assert d.events[-1]["choice"] == "tech away"


def test_the_masters_path_stops_at_its_first_attack():
    assert practice.punish_path("dash in → jump in → down air") == "dash in → jump in → down air"
    assert practice.punish_path("wavedash in → up tilt → up tilt") == "wavedash in → up tilt"
    assert practice.punish_path("jump-cancel grab → up throw") == "jump-cancel grab"
    assert practice.punish_path("dash in → crouch") == "dash in → crouch" and practice.punish_path(None) is None
