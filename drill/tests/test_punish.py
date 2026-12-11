"""Punish practice on a real server: a game's conversions, a rep against chosen DI / tech / getup
options, the master's tries against the same options, and the Train index and decks
(drill/punish.py, drill/defender.py, drill/practice.py, drill/conversions.py)."""
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conftest import sim_takes_seeds   # noqa: E402
from test_api import Stream, parse_slp, usable   # noqa: E402

pytestmark = [pytest.mark.slow, pytest.mark.sim, pytest.mark.replays]

TECH_STATES = {199: "in place", 200: "roll", 201: "roll"}


def punishes(server, g):
    st, r = server.get(f"/api/punishes/{g['id']}")
    assert st == 200, r
    return r["conversions"]


def a_knockdown(server, games):
    """(game, move): one of the player's hits after which the opponent missed a tech, not in the
    first seconds (the run-up needs room) and with the player free soon after."""
    for g in games.values():
        if g.get("unsupported") or (g is not games["plain"] and not sim_takes_seeds()):
            continue
        st, r = server.get(f"/api/punishes/{g['id']}")
        if st != 200:
            continue
        for c in r["conversions"]:
            for m in c["moves"] if c["by"] == "me" else ():
                if m.get("floor") == "missed tech" and m["script_start"] > 200 and m.get("attacker_free"):
                    return g, m
    pytest.skip("no knockdown by the player in the test replays")


def test_punishes_lists_both_sides_conversions(server, games):
    g = usable(games)
    convs = punishes(server, g)
    assert convs and {c["by"] for c in convs} <= {"me", "opp"} and any(c["by"] == "me" for c in convs)
    assert [c["start_frame"] for c in convs] == sorted(c["start_frame"] for c in convs)
    for c in convs:
        assert c["ended"] and c["n_moves"] == len(c["moves"]) and c["ending"]["last_hit_frame"] >= c["start_frame"]
        for m in c["moves"]:
            assert m["name"] and m["script_start"] <= m["last_hit_frame"] and m["frame"] <= m["last_hit_frame"]
    assert server.get("/api/punishes/nope")[0] == 404


def run_defended(server, g, start, tmp_path, keep=None, go=True, **opt):
    body = dict(game=g["id"], frame=0, defend=dict(start=start, **opt))
    if keep:
        body["keep"] = keep
    st, s = server.post("/api/live", body)
    assert st == 200, s
    sid = s["id"]
    st_ = server.wait_live(sid, ("ready", "error"))
    assert st_["state"] == "ready", st_["error"]
    assert st_["moment"] >= start and st_["start"] <= start - 20 and st_["defend"]["start"] == start
    if not go:
        return sid, st_
    stream = Stream(server, sid)
    assert server.post(f"/api/live/{sid}/go", dict(speed=1.0))[1] == dict(ok=True)
    done = server.wait_live(sid, ("done", "error", "stopped"), timeout=180)
    assert done["state"] == "done", done["error"]
    stream.join(10)
    code, att = server.get(f"/api/live/{sid}/attempt.slp", raw=True)
    assert code == 200
    return parse_slp(att, tmp_path, f"{sid}.slp"), done


def opp_states(slp, port, lo, hi):
    import numpy as np
    ids = np.asarray(slp.frames.id)
    st = np.asarray(slp.frames.ports[port].leader.post.state)
    x = np.asarray(slp.frames.ports[port].leader.post.position.x)
    keep = (ids >= lo) & (ids <= hi)
    return ids[keep], st[keep], x[keep]


def test_the_opponent_takes_the_chosen_tech_and_the_rep_ends_by_itself(server, games, tmp_path):
    g, m = a_knockdown(server, games)
    start = m["script_start"]
    opp = server.get(f"/api/game/{g['id']}")[1]["opp"]["port"]
    reps0 = server.get("/api/train")[1]["practice"]["reps"]
    for tech in ("in place", "in", "away", "miss"):
        slp, done = run_defended(server, g, start, tmp_path, di="none", tech=tech, getup="stand", air="fall")
        d, pun = done["defend"], done["result"]["punish"]
        assert (d["kind"], d["di"], d["tech"], d["air"]) == ("techchase", "none", tech, "fall")
        assert pun["verdict"] in ("punished", "late", "missed", "got hit") and pun["ended"] in ("escaped", "kill", "you were hit", "time")
        assert done["result"]["frames"] < 420, "the rep ends by itself, before the cap"
        ev = [e for e in pun["their"] if e["what"] == "tech"]
        assert pun["their"][0]["what"] == "di" and pun["their"][0]["choice"] == "none"
        if not ev:
            continue                              # hit again (or dead) before they landed
        ids, st_, x = opp_states(slp, opp, start, start + 300)
        floor = next(i for i, s in enumerate(st_) if s in (183, 191, 199, 200, 201))
        want = {"in place": (199,), "miss": (183, 191)}.get(tech, (200, 201))
        assert st_[floor] in want, (tech, int(st_[floor]))      # no refusals: the sim takes the option
        assert ev[0]["choice"] in {"in place": ("tech in place",), "miss": ("miss",)}.get(tech, (f"tech {tech}", "tech roll"))
    assert server.get("/api/train")[1]["practice"]["reps"] == reps0 + 4, "every finished rep is logged"


def test_bad_practice_requests(server, games):
    g, m = a_knockdown(server, games)
    start = m["script_start"]
    for defend, word in ((dict(start=start + 1), "hits"), (dict(start=start, di="sideways"), "Unknown"),
                         (dict(start=start, tech="maybe"), "Unknown"), (dict(start=start, air="float"), "Unknown"),
                         (dict(di="none"), "Bad")):
        for route in ("/api/live", "/api/branch"):
            st, r = server.post(route, dict(game=g["id"], frame=0, k=2, defend=defend))
            assert st == 400 and word in r["error"], (route, defend, r)


def test_the_masters_tries_face_the_same_options(server, games, tmp_path):
    g, m = a_knockdown(server, games)
    opp = server.get(f"/api/game/{g['id']}")[1]["opp"]["port"]
    st, job = server.post("/api/branch", dict(game=g["id"], k=3, horizon=0,
                                              defend=dict(start=m["script_start"], di="none", tech="miss", getup="stand", air="fall")))
    assert st == 200, job
    assert job["frame"] >= m["script_start"] and job["defend"]["start"] == m["script_start"]
    job = server.wait_job(job)
    assert job["state"] == "done", job.get("error")
    opts = job["options"]
    assert len(opts) == 3
    for o in opts:
        pun = o["punish"]
        assert pun["verdict"] in ("punished", "late", "missed", "got hit") and pun["ended"]
        assert (pun["hit_after"] is None) == (pun["hits"] == 0)
        code, data = server.get(o["url"], raw=True)
        assert code == 200
        ids, st_, x = opp_states(parse_slp(data, tmp_path, f"try{o['i']}.slp"), opp, m["script_start"], m["script_start"] + 500)
        assert len(set(ids.tolist())) == len(ids), "a try that ended early holds each frame once"
        for e in pun["their"]:
            if e["what"] == "tech":
                assert e["choice"] == "miss"          # forced on every knockdown of the try, not only the first


def test_the_train_index_decks_and_preparing_the_next_rep(server, games, tmp_path):
    import time
    t0 = time.time()
    while time.time() - t0 < 120:
        st, tr = server.get("/api/train")
        if st == 200 and tr["ready"] and tr["kinds"]:
            break
        time.sleep(0.5)
    assert tr["ready"] and tr["indexed"] == tr["games"] > 0
    kinds = {k["kind"]: k for k in tr["kinds"]}
    assert "techchase" in kinds and "followup" in kinds
    for k in kinds.values():
        assert k["total"] == k["punished"] + k["late"] + k["none"] and 0 <= k["rate"] <= 1 and k["name"] and k["blurb"]
    by_id = {g["id"]: g for g in games.values()}
    started = []
    for kind in kinds:
        st, deck = server.get(f"/api/train/deck?kind={kind}&n=50&seed=3")
        assert st == 200 and deck["total"] >= len(deck["items"]) > 0, (kind, deck)
        for it in deck["items"]:
            assert it["kind"] == kind and it["game"] in by_id and it["original"]["outcome"] in ("late", "none")
            assert not by_id[it["game"]].get("unsupported") and it["air"] in ("fall", "bot")
        it = next((i for i in deck["items"] if sim_takes_seeds() or by_id[i["game"]] is games["plain"]), None)
        if it is not None:
            started.append(it)
    assert started, "no deck item in a game this sim can play"
    assert server.get("/api/train/deck?kind=techchase&opp=NOBODY")[1] == dict(total=0, real=0, items=[])
    assert server.get("/api/train/deck?n=x")[0] == 400
    # a rep from a deck item, with the next one prepared while it plays
    a, b = started[0], started[-1]
    first, _ = run_defended(server, by_id[a["game"]], a["start"], tmp_path, go=False, air=a["air"])
    second, st2 = run_defended(server, by_id[b["game"]], b["start"], tmp_path, go=False, keep=first, air=b["air"])
    assert server.get(f"/api/live/{first}")[1]["state"] == "ready", "the kept attempt goes on"
    assert server.post(f"/api/live/{first}/go", dict(speed=1.0))[1] == dict(ok=True)
    done = server.wait_live(first, ("done", "error", "stopped"), timeout=180)
    assert done["state"] == "done" and done["result"]["punish"]["verdict"]
    assert server.get(f"/api/live/{second}")[1]["state"] == "ready", "the prepared attempt waited"
    assert server.post(f"/api/live/{second}/go", dict(speed=1.0))[1] == dict(ok=True)
    done = server.wait_live(second, ("done", "error", "stopped"), timeout=180)
    assert done["state"] == "done" and done["result"]["punish"]["verdict"], done["error"]
