"""Punish practice: the list of a game's conversions, and a live attempt where the opponent follows
a scripted DI and floor option (drill/punish.py, drill/defender.py, drill/conversions.py)."""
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


def run_defended(server, g, m, tmp_path, **opt):
    st, s = server.post("/api/live", dict(game=g["id"], frame=0, defend=dict(start=m["script_start"], **opt)))
    if st == 400:
        return None, s
    assert st == 200, s
    sid = s["id"]
    st_ = server.wait_live(sid, ("ready", "error"))
    assert st_["state"] == "ready", st_["error"]
    assert st_["moment"] >= m["script_start"] and st_["start"] <= m["script_start"] - 20
    assert st_["defend"]["start"] == m["script_start"]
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


def test_the_opponent_takes_the_chosen_floor_option(server, games, tmp_path):
    g, m = a_knockdown(server, games)
    st, detail = server.get(f"/api/game/{g['id']}")
    opp = detail["opp"]["port"]
    seen = {}
    for tech in ("in place", "left", "right", "miss"):
        slp, done = run_defended(server, g, m, tmp_path, di="none", tech=tech)
        if slp is None:
            seen[tech] = done["error"]
            continue
        ids, st_, x = opp_states(slp, opp, m["script_start"], m["script_start"] + 200)
        floor = next((i for i, s in enumerate(st_) if s in (183, 191, 199, 200, 201)), None)
        assert floor is not None, (tech, "the opponent never hit the floor")
        if tech == "miss":
            assert st_[floor] in (183, 191)
        elif tech == "in place":
            assert st_[floor] == 199
        else:
            assert st_[floor] in (200, 201)
            dx = x[min(len(x) - 1, floor + 25)] - x[floor]
            assert (dx > 0) == (tech == "right"), (tech, dx)
        assert done["defend"]["over"], "the script hands over to the bot"
        seen[tech] = "ok"
    # every option either came out or was refused in words (a tech can be locked out at a given hit)
    assert seen["miss"] == "ok" and all(v == "ok" or "tech" in v for v in seen.values()), seen


def test_di_only_and_bad_options(server, games, tmp_path):
    g, m = a_knockdown(server, games)
    slp, done = run_defended(server, g, m, tmp_path, di="left", tech="bot")
    assert slp is not None and done["defend"]["di_only"] and done["defend"]["over"] == "launched"
    assert done["result"]["frames"] >= 2 and "first_hit" in done["result"]
    st, r = server.post("/api/live", dict(game=g["id"], frame=0, defend=dict(start=m["script_start"] + 1, di="none", tech="miss")))
    assert st == 400 and "hits" in r["error"]
    st, r = server.post("/api/live", dict(game=g["id"], frame=0, defend=dict(start=m["script_start"], di="sideways")))
    assert st == 400


def test_the_masters_tries_face_the_same_scripted_option(server, games, tmp_path):
    g, m = a_knockdown(server, games)
    st, detail = server.get(f"/api/game/{g['id']}")
    opp = detail["opp"]["port"]
    st, job = server.post("/api/branch", dict(game=g["id"], k=3, horizon=0, defend=dict(start=m["script_start"], di="none", tech="miss")))
    assert st == 200, job
    assert job["frame"] >= m["script_start"] and job["defend"]["start"] == m["script_start"]
    job = server.wait_job(job)
    assert job["state"] == "done", job.get("error")
    opts = job["result"]["options"] if "result" in job else job["options"]
    assert len(opts) == 3 and all("first_hit" in o for o in opts)
    for o in opts:
        code, data = server.get(o["url"], raw=True)
        assert code == 200
        ids, st_, x = opp_states(parse_slp(data, tmp_path, f"try{o['i']}.slp"), opp, m["script_start"], m["script_start"] + 200)
        fi = next((i for i, s in enumerate(st_) if s in (183, 191, 199, 200, 201)), None)
        # no tech; unless the master hit them again before they landed (the script ends there and
        # the opponent's model plays on)
        hit_before = o["first_hit"] is not None and (fi is None or job["frame"] + o["first_hit"] <= ids[fi])
        assert (fi is not None and st_[fi] in (183, 191)) or hit_before, (o["i"], fi, o["first_hit"], job["frame"])
    st, r = server.post("/api/branch", dict(game=g["id"], k=2, defend=dict(start=m["script_start"] + 1, di="none", tech="miss")))
    assert st == 400
