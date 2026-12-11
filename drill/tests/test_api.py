"""Drill's HTTP API, against a private server (free port, temp COACH_HOME, copies of a few of the
player's replays). Needs the native sim, the models under runs/ and replays; everything here is slow.

Kept small so it also runs on the CPU: 2-4 tries, short horizons.
"""
import json, os, shutil, threading, time, urllib.request
from pathlib import Path

import pytest

from conftest import sim_takes_seeds

pytestmark = [pytest.mark.slow, pytest.mark.sim, pytest.mark.replays]


def parse_slp(data, tmp_path, name="x.slp"):
    from peppi_py import read_slippi
    p = tmp_path / name
    p.write_bytes(data)
    return read_slippi(str(p))


def children(pid, name="melee_linux"):
    """PIDs of the server's sim processes."""
    out = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                stat = (d / "stat").read_text()
                comm, rest = stat[stat.index("(") + 1:stat.rindex(")")], stat[stat.rindex(")") + 2:].split()
                if int(rest[1]) == pid and comm.startswith(name[:15]):
                    out.append(int(d.name))
            except (OSError, ValueError):
                pass
    return out


def a_decision(server, game, where=0.5):
    """A decision frame about `where` of the way through the game."""
    d = server.get(f"/api/game/{game['id']}")[1]
    want = d["last"] * where
    return min((p["frame"] for p in d["points"]), key=lambda f: abs(f - want))


def branch(server, game, frame, k=2, horizon=30, **kw):
    st, job = server.post("/api/branch", dict(game=game["id"], frame=frame, k=k, horizon=horizon, **kw))
    assert st == 200, job
    return server.wait_job(job)


def usable(games):
    """A game the sim on this machine can replay (any kind with a new sim; a plain one otherwise)."""
    return games["plain"]


# ── status, files, setup ─────────────────────────────────────────────────────────────────────

def test_status(server, replay_set, replay_dir):
    st, s = server.get("/api/status")
    assert st == 200
    assert s["me"] == replay_set["me"] and s["replay_dir"] == str(replay_dir) and s["replay_dir_exists"]
    assert s["games"] == len(list(replay_dir.glob("*.slp"))) and s["scanning"] is False
    assert s["device"] in ("cuda", "cpu") and s["gpu"] == (s["device"] == "cuda")
    assert (s["device_note"] is None) == (s["device"] == "cuda")     # the processor always comes with a reason
    assert s["sim"]["ok"] is True
    assert (s["sim"]["note"] is None) == sim_takes_seeds()
    assert s["iso"]["ok"] is True and s["codes"][0][0] == replay_set["me"]


def test_page_and_static_files(server):
    st, html = server.get("/", raw=True)
    assert st == 200 and b"<title>Drill</title>" in html
    for path in ("/app.js", "/pad.js", "/iso.js", "/app.css", "/viewer/embed.html"):
        st, body = server.get(path, raw=True)
        assert st == 200 and len(body) > 200, path


def test_unknown_paths_and_traversal_are_404(server):
    for path in ("/nope", "/api/nope", "/../serve.py", "/%2e%2e/serve.py", "/viewer/../../serve.py", "/api/job/zzz"):
        st, body = server.get(path, raw=True)
        assert st == 404, path
        assert b"def main" not in body
    assert server.post("/api/nope")[0] == 404


def test_game_files_from_the_iso(server):
    st, body = server.get("/gamefiles/PlFx.dat", raw=True)
    assert st == 200 and len(body) > 100000
    req = urllib.request.Request(f"http://127.0.0.1:{server.port}/gamefiles/PlFx.dat", method="HEAD")
    with urllib.request.urlopen(req) as r:
        assert r.status == 200 and int(r.headers["Content-Length"]) == len(body) and r.read() == b""
    assert server.get("/gamefiles/NoSuchFile.dat")[0] == 404


def test_models_listing(server):
    st, m = server.get("/api/models")
    assert st == 200
    t0 = time.time()
    while m["downloading"] and time.time() - t0 < 30:      # (a start-up fetch, refused at once: the tests run offline)
        time.sleep(0.2)
        m = server.get("/api/models")[1]
    assert m["downloading"] is False, m["downloads"]
    assert all(d["state"] in ("done", "error") and d["bytes"] >= 0 for d in m["downloads"].values())
    assert m["chars"]["FOX"]["policy"] is True and m["chars"]["FALCO"]["policy"] is True


# ── library and games ────────────────────────────────────────────────────────────────────────

def test_games_list(server, games, replay_set):
    st, d = server.get("/api/games")
    assert st == 200 and d["me"] == replay_set["me"]
    assert len(d["games"]) == len(games)
    for g in d["games"]:
        assert g["unsupported"] is None and g["me"]["code"] == replay_set["me"] and g["opp"]["code"]
        assert g["frames"] > 3000 and g["result"] in ("win", "loss", None) and "sim_note" not in g
    starts = [g["start"] for g in d["games"]]
    assert starts == sorted(starts, reverse=True)


def test_game_detail(server, games):
    g = games["plain"]
    st, d = server.get(f"/api/game/{g['id']}")
    assert st == 200 and d["id"] == g["id"] and d["first"] == -123 and d["last"] == g["frames"]
    assert d["summary"]["sim_note"] is None
    fr = [p["frame"] for p in d["points"]]
    assert len(fr) > 20 and fr == sorted(fr) and fr[0] >= 0 and fr[-1] <= d["last"]
    assert all(p["did"] and p["wait"] >= 1 for p in d["points"])
    n = d["last"] - d["first"] + 1
    assert d["series"]["frame0"] == -123 and len(d["series"]["me_pct"]) == n == len(d["series"]["opp_stocks"])
    assert not any(k.startswith("_") for k in d)


def test_replay_download_is_the_file(server, games, replay_dir):
    g = games["plain"]
    st, body = server.get(f"/api/game/{g['id']}/replay.slp", raw=True)
    assert st == 200 and body == (replay_dir / g["file"]).read_bytes()


def test_unknown_game_is_404_everywhere(server):
    for path in ("/api/game/zzzz", "/api/game/zzzz/replay.slp", "/api/game/zzzz/state?f=10"):
        st, d = server.get(path)
        assert st == 404 and "isn't in your replay folder" in d["error"]
    for path in ("/api/branch", "/api/live", "/api/test", "/api/earlier", "/api/lab", "/api/review"):
        st, d = server.post(path, dict(game="zzzz", frame=10, at=10, place={}))
        assert st == 404 and "isn't in your replay folder" in d["error"], path


def test_game_state(server, games):
    g = games["plain"]
    st, s = server.get(f"/api/game/{g['id']}/state?f=1200")
    assert st == 200 and s["frame"] == 1200 and len(s["players"]) == 2
    assert sum(p["me"] for p in s["players"]) == 1
    assert server.get(f"/api/game/{g['id']}/state?f=99999999")[1]["frame"] == g["frames"]
    assert server.get(f"/api/game/{g['id']}/state?f=-5000")[1]["frame"] == -123
    assert server.get(f"/api/game/{g['id']}/state")[1]["frame"] == 0


def test_requests_with_missing_fields_are_400_not_500(server, games):
    g = games["plain"]
    for path, body in (("/api/branch", dict(game=g["id"])), ("/api/live", dict(game=g["id"])),
                       ("/api/branch", dict(game=g["id"], frame="soon")), ("/api/lab", dict(game=g["id"]))):
        st, d = server.post(path, body)
        assert st == 400 and d["error"].startswith("Bad request"), (path, st, d)
    assert server.post("/api/test", dict(game=g["id"], frame=100))[1]["error"] == "bad try"


# ── what would a master do ───────────────────────────────────────────────────────────────────

def test_branch_gives_tries_with_their_replays(server, games, tmp_path):
    g = usable(games)
    f = a_decision(server, g, 0.3)
    j = branch(server, g, f, k=3, horizon=40)
    assert j["state"] == "done", j.get("error")
    assert j["exact"] is True and j["frame"] == f and j["k"] == 3 and j["horizon"] == 40 and j["progress"] == 1.0
    assert len(j["options"]) == 3 and j["you"]["label"]
    me_port = g["me"]["port"]
    for o in j["options"]:
        assert o["label"] and o["group"] == o["label"].split(" → ")[0] and o["opp_label"]
        assert o["dealt"] >= 0 and o["taken"] >= 0 and o["url"] == f"/api/branch/{j['id']}/{o['i']}.slp"
    st, data = server.get(j["options"][0]["url"], raw=True)
    assert st == 200
    rep = parse_slp(data, tmp_path)
    import numpy as np
    ids = np.asarray(rep.frames.id)
    assert ids[0] == -123 and ids[-1] >= f + 39        # the real game up to the moment, then the try
    st, only = server.get(j["options"][0]["url"] + f"?only={me_port}", raw=True)
    assert st == 200 and len(only) < len(data)
    one = parse_slp(only, tmp_path, "only.slp")
    assert [int(p.port) for p in one.start.players] == [me_port]      # (peppi lists only the players present)
    assert server.get(f"/api/branch/{j['id']}/99.slp")[0] == 404
    assert server.get(f"/api/job/{j['id']}")[1]["state"] == "done"


def test_branch_auto_horizon_covers_the_stretch_and_three_seconds(server, games):
    g = usable(games)
    j = branch(server, g, a_decision(server, g, 0.2), k=2, horizon=0)
    assert j["state"] == "done", j.get("error")
    assert j["horizon"] == j["stretch"] + 180 and 20 <= j["stretch"] <= 60


def test_branch_frames_at_the_very_start_and_end_are_clamped_into_the_game(server, games):
    g = usable(games)
    for asked, got in ((-123, 0), (-5000, 0), (0, 0), (g["frames"], g["frames"] - 2), (10 ** 7, g["frames"] - 2),
                       (g["frames"] - 2, g["frames"] - 2)):
        j = branch(server, g, asked, k=2, horizon=20)
        assert j["state"] == "done", (asked, j.get("error"))
        assert j["frame"] == got and j["exact"] is True and len(j["options"]) == 2, asked


def late_frames(server, g):
    d = server.get(f"/api/game/{g['id']}")[1]
    return [min((p["frame"] for p in d["points"]), key=lambda f: abs(f - d["last"] * w)) for w in (0.4, 0.7, 0.97)]


def test_late_moments_of_a_slippi_320_game_play_out(server, games, need_new_sim):
    """2026-12-09: 28 "The simulator lost sync with this replay" errors in one session. Every game
    recorded as Slippi 3.20 hashes its per-frame seeds; the sim ran its own rule, drifted (first
    at 0:26 of the game used here) and its match ended before the later moments."""
    if "hashed" not in games:
        pytest.skip("no Slippi 3.20 game among the replays")
    for f in late_frames(server, games["hashed"]):
        j = branch(server, games["hashed"], f)
        assert j["state"] == "done", (f, j.get("error"))
        assert j["exact"] is True and j["frame"] == f


def test_late_moments_of_a_game_whose_seed_counter_jumps_play_out(server, games, need_new_sim):
    if "jumps" not in games:
        pytest.skip("no game with a jumping seed counter among the replays")
    for f in late_frames(server, games["jumps"]):
        j = branch(server, games["jumps"], f)
        assert j["state"] == "done" and j["exact"] is True, (f, j.get("error"))


def test_an_older_sim_refuses_games_it_cannot_replay_and_says_what_to_do(server, games):
    """Until the sim is rebuilt: a plain message up front, not a wrong replay or a late failure."""
    if sim_takes_seeds():
        pytest.skip("this sim takes per-frame seeds: nothing is refused")
    from seeds import SIM_TOO_OLD
    for kind in ("hashed", "jumps"):
        if kind not in games:
            continue
        g = games[kind]
        assert server.get(f"/api/game/{g['id']}")[1]["summary"]["sim_note"] == SIM_TOO_OLD
        for path, body in (("/api/branch", dict(frame=600)), ("/api/live", dict(frame=600)),
                           ("/api/test", dict(frame=600, you=True)), ("/api/earlier", dict(frame=600)),
                           ("/api/lab", dict(at=600, place={}))):
            st, d = server.post(path, dict(game=g["id"], **body))
            assert (st, d["error"]) == (400, SIM_TOO_OLD), path
    assert "rebuilt" in server.get("/api/status")[1]["sim"]["note"]
    assert branch(server, games["plain"], 600)["state"] == "done"      # games it can replay still work


def test_several_requests_at_once_all_finish(server, games):
    g = usable(games)
    fs = [a_decision(server, g, w) for w in (0.1, 0.35, 0.6, 0.85)]
    out = [None] * len(fs)

    def one(i):
        out[i] = branch(server, g, fs[i], k=2, horizon=25)
    ths = [threading.Thread(target=one, args=(i,)) for i in range(len(fs))]
    [t.start() for t in ths]
    [t.join(300) for t in ths]
    assert [j and j["state"] for j in out] == ["done"] * 4, [j and j.get("error") for j in out]
    assert all(j["exact"] is True and len(j["options"]) == 2 for j in out)
    assert children(server.proc.pid) == []          # no sim left running


def test_cancel(server, games):
    g = usable(games)
    f = a_decision(server, g, 0.15)
    st, job = server.post("/api/branch", dict(game=g["id"], frame=f, k=2, horizon=6000))
    t0 = time.time()
    while time.time() - t0 < 120:
        j = server.get(f"/api/job/{job['id']}")[1]
        if j["state"] == "running" and j["progress"] > 0:
            break
        time.sleep(0.1)
    assert j["state"] == "running", j
    assert server.post(f"/api/job/{job['id']}/cancel")[1] == dict(ok=True)
    j = server.wait_job(j, timeout=30)
    assert j["state"] == "cancelled"
    assert not (server.home / "branches" / job["id"]).exists()
    time.sleep(0.5)
    assert children(server.proc.pid) == []
    assert server.post(f"/api/job/{job['id']}/cancel")[1] == dict(ok=False)      # already over
    assert server.post("/api/job/nope/cancel")[1] == dict(ok=False)
    done = branch(server, g, f)                                                 # the queue goes on
    assert done["state"] == "done"
    assert server.post(f"/api/job/{done['id']}/cancel")[1] == dict(ok=False)


def test_cancel_a_queued_request(server, games):
    g = usable(games)
    f = a_decision(server, g, 0.25)
    first = server.post("/api/branch", dict(game=g["id"], frame=f, k=2, horizon=400))[1]
    second = server.post("/api/branch", dict(game=g["id"], frame=f, k=2, horizon=20))[1]
    assert server.post(f"/api/job/{second['id']}/cancel")[1] == dict(ok=True)
    assert server.get(f"/api/job/{second['id']}")[1]["state"] == "cancelled"
    server.post(f"/api/job/{first['id']}/cancel")
    assert server.wait_job(first, timeout=60)["state"] in ("cancelled", "done")
    assert server.get(f"/api/job/{second['id']}")[1]["state"] == "cancelled"     # it never ran


# ── try it yourself / practice ───────────────────────────────────────────────────────────────

class Stream(threading.Thread):
    """Collects a live session's server-sent events."""

    def __init__(self, server, sid):
        super().__init__(daemon=True)
        self.url = f"http://127.0.0.1:{server.port}/api/live/{sid}/stream"
        self.frames, self.states = [], []
        self.start()

    def run(self):
        import base64
        with urllib.request.urlopen(self.url, timeout=120) as r:
            kind = None
            for line in r:
                line = line.decode().rstrip("\n")
                if line.startswith("event: "):
                    kind = line[7:]
                elif line.startswith("data: "):
                    if kind == "f":
                        self.frames.append(base64.b64decode(line[6:]))
                    else:
                        self.states.append(json.loads(line[6:]))
                        if self.states[-1]["state"] in ("done", "error", "stopped"):
                            return


def frame_ids(chunks):
    """Frame numbers of the Frame Start events (0x3A, then the frame as a big-endian i32) in streamed chunks."""
    import struct
    return [struct.unpack_from(">i", c, 1)[0] for c in chunks if c[:1] == b"\x3a"]


def test_the_stream_has_every_frame_even_when_go_comes_first(server, followed):
    g, f, _ = followed
    for _ in range(3):
        s = start_live(server, g, f, lead=10)
        assert server.wait_live(s["id"], ("ready", "error"))["state"] == "ready"
        server.post(f"/api/live/{s['id']}/go", dict(speed=1.0))
        time.sleep(0.2)                                       # a dozen frames go by before anyone listens
        stream = Stream(server, s["id"])
        st = server.wait_live(s["id"], ("done", "error"), timeout=240)
        assert st["state"] == "done", st["error"]
        stream.join(10)
        ids = frame_ids(stream.frames)
        assert ids and ids == list(range(f - 10, f - 10 + len(ids)))


def start_live(server, g, frame, **kw):
    st, s = server.post("/api/live", dict(game=g["id"], frame=frame, **kw))
    assert st == 200, s
    return s


@pytest.fixture
def followed(server, games):
    """(game, frame, a finished master request to follow)."""
    g = usable(games)
    f = a_decision(server, g, 0.45)
    j = branch(server, g, f, k=2, horizon=0)
    assert j["state"] == "done", j.get("error")
    return g, f, j


def test_live_attempt_end_to_end(server, followed, tmp_path):
    g, f, j = followed
    s = start_live(server, g, f, lead=20, follow=dict(job=j["id"], **{"try": 0}))
    sid = s["id"]
    assert s["moment"] == f and s["start"] == f - 20 and s["bot_kind"] in ("S RL", "default")
    st = server.wait_live(sid, ("ready", "error"))
    assert st["state"] == "ready", st["error"]
    assert st["end"] == f + j["stretch"] + 180 and 0.25 <= st["max_speed"] <= 1.0 and st["sizes"]
    code, prefix = server.get(f"/api/live/{sid}/prefix.slp", raw=True)
    assert code == 200
    import numpy as np
    pre = parse_slp(prefix, tmp_path, "prefix.slp")          # (also: peppi reads the extra metadata)
    assert np.asarray(pre.frames.id)[-1] == f - 21           # everything before the lead-in's first frame
    stream = Stream(server, sid)
    assert server.post(f"/api/live/{sid}/pad", dict(stick=[0, 0], buttons=[]))[1] == dict(ok=True)
    assert server.post(f"/api/live/{sid}/go", dict(speed=1.0))[1] == dict(ok=True)
    st = server.wait_live(sid, ("done", "error", "stopped"), timeout=180)
    assert st["state"] == "done", st["error"]
    r = st["result"]
    assert r["frames"] >= 2 and r["label"] and r["move"] == r["label"].split(" → ")[0]
    assert r["timing"]["ticks"] >= r["frames"] and isinstance(r["complete"], bool)
    if r["complete"]:
        assert r["frames"] > j["stretch"]
    stream.join(10)
    assert [x["state"] for x in stream.states][-1] == "done" and "live" in [x["state"] for x in stream.states]
    assert len(stream.frames) >= 20 + r["frames"] - 1        # the lead-in and the attempt, frame by frame
    assert frame_ids(stream.frames)[0] == f - 20
    late = Stream(server, sid)                                # a stream opened late gets all of it too
    late.join(10)
    assert late.frames == stream.frames and late.states[-1]["state"] == "done"
    code, att = server.get(f"/api/live/{sid}/attempt.slp", raw=True)
    assert code == 200
    ids = np.asarray(parse_slp(att, tmp_path, "attempt.slp").frames.id)
    assert ids[0] == -123 and ids[-1] >= f
    # the next attempt takes its place; the finished one stays downloadable
    s2 = start_live(server, g, f, lead=20, follow=dict(job=j["id"], **{"try": 1}))
    assert server.get(f"/api/live/{sid}")[0] == 404
    assert server.get(f"/api/live/{sid}/attempt.slp", raw=True)[1] == att
    server.wait_live(s2["id"], ("ready", "error"))
    assert server.post(f"/api/live/{s2['id']}/stop")[1] == dict(ok=True)
    assert server.wait_live(s2["id"], ("stopped",))["state"] == "stopped"


def test_two_attempts_at_the_same_moment_have_different_prefixes(server, followed):
    g, f, j = followed
    out = []
    for _ in range(2):
        s = start_live(server, g, f, lead=20)
        assert server.wait_live(s["id"], ("ready", "error"))["state"] == "ready"
        out.append(server.get(f"/api/live/{s['id']}/prefix.slp", raw=True)[1])
    server.post(f"/api/live/{s['id']}/stop")
    assert len(out[0]) > 1000 and out[0] != out[1] and out[0][-256:] != out[1][-256:]


def test_live_lead_is_kept_between_10_and_60_frames(server, followed):
    g, f, _ = followed
    for lead, want in ((5, 10), (10, 10), (20, 20), (60, 60), (999, 60), (None, 60)):
        s = start_live(server, g, f, **({} if lead is None else dict(lead=lead)))
        assert s["moment"] - s["start"] == want, lead
    server.post(f"/api/live/{s['id']}/stop")
    assert server.wait_live(s["id"], ("stopped",))["state"] == "stopped"


def test_a_replaced_attempt_stops_quietly(server, followed):
    """It used to end in state "error" with the text "stopped" and a traceback in the log."""
    g, f, _ = followed
    n0 = server.log_text().count("Traceback")
    ids = [start_live(server, g, f)["id"] for _ in range(4)]       # each replaces the one before, mid-preparation
    assert server.wait_live(ids[-1], ("ready", "error"))["state"] == "ready"
    for sid in ids[:-1]:
        assert server.get(f"/api/live/{sid}")[0] == 404
    server.post(f"/api/live/{ids[-1]}/stop")
    server.wait_live(ids[-1], ("stopped",))
    time.sleep(0.3)
    assert server.log_text().count("Traceback") == n0
    assert children(server.proc.pid) == []


def test_live_unknown_session(server):
    assert server.get("/api/live/nosuch")[0] == 404
    assert server.get("/api/live/nosuch/attempt.slp")[0] == 404
    for what in ("pad", "go", "stop"):
        st, d = server.post(f"/api/live/nosuch/{what}")
        assert st == 404 and "over" in d["error"]


def test_live_speeds(server, followed):
    g, f, j = followed
    for speed in (0.75, 0.5):
        s = start_live(server, g, f, lead=10, follow=dict(job=j["id"], **{"try": 0}))
        st = server.wait_live(s["id"], ("ready", "error"))
        assert st["state"] == "ready", st["error"]
        server.post(f"/api/live/{s['id']}/go", dict(speed=speed))
        t0 = time.time()
        st = server.wait_live(s["id"], ("done", "error"), timeout=240)
        took = time.time() - t0
        assert st["state"] == "done", st["error"]
        assert st["speed"] == min(speed, st["max_speed"])
        played = 10 + st["result"]["frames"]
        assert took >= 0.9 * played / (60 * st["speed"]) - 0.5      # it really ran slower than full speed


def play_out(server, sid, timeout=240):
    st = server.wait_live(sid, ("ready", "error"))
    assert st["state"] == "ready", st["error"]
    server.post(f"/api/live/{sid}/go", dict(speed=1.0))
    st = server.wait_live(sid, ("done", "error"), timeout=timeout)
    assert st["state"] == "done", st["error"]
    return st


def test_live_at_the_very_start_and_end_of_a_game(server, games):
    g = usable(games)
    s = start_live(server, g, -5000)                 # before the game: the earliest moment with a lead-in
    assert (s["moment"], s["start"]) == (-63, -123)
    st = play_out(server, s["id"])
    assert st["result"]["frames"] >= 2
    s = start_live(server, g, 10 ** 7, lead=10)      # past the end: two frames before the last one
    assert s["moment"] == g["frames"] - 2
    st = play_out(server, s["id"])
    assert st["result"]["frames"] >= 1 and st["result"]["complete"] in (True, False)
    assert children(server.proc.pid) == []


def test_live_in_the_lab(server, games):
    g = usable(games)
    state = server.get(f"/api/game/{g['id']}/state?f=900")[1]
    place = {str(p["port"]): [(-20.0 if p["me"] else 20.0), 0.0, (1 if p["me"] else -1), 30.0] for p in state["players"]}
    st, s = server.post("/api/live", dict(game=g["id"], lab=dict(at=900, place=place,
                                                               states={str(p["port"]): "stand" for p in state["players"]})))
    assert st == 200, s
    st = play_out(server, s["id"])
    assert st["moment"] > 900 and st["start"] == st["moment"] and st["unsettled"] == []
    assert st["result"]["label"] is None and st["result"]["frames"] >= 2      # lab attempts aren't checked for a move


def test_requests_wait_while_someone_plays_and_go_on_after(server, followed):
    g, f, _ = followed
    s = start_live(server, g, f)
    assert server.wait_live(s["id"], ("ready", "error"))["state"] == "ready"
    job = server.post("/api/branch", dict(game=g["id"], frame=f, k=2, horizon=30))[1]
    time.sleep(4)
    held = server.get(f"/api/job/{job['id']}")[1]
    assert held["state"] in ("queued", "loading", "running") and held["progress"] < 1.0
    server.post(f"/api/live/{s['id']}/stop")
    assert server.wait_job(held, timeout=120)["state"] == "done"


# ── test this move, earlier decisions, the lab ───────────────────────────────────────────────

def test_test_this_move(server, followed):
    g, f, j = followed
    if not g["reviewable"]:
        pytest.skip("no review model for this character")
    st, t = server.post("/api/test", dict(game=g["id"], frame=f, job=j["id"], **{"try": 0}, k=4))
    assert st == 200
    t = server.wait_job(t)
    assert t["state"] == "done", t.get("error")
    assert 2 <= len(t["tries"]) <= 4 and t["move"] and 0 <= t["same"] <= len(t["tries"]) and t["forced"] >= 1
    assert t["p10"] <= t["p50"] <= t["p90"] and sum(r[1] for r in t["responses"]) == len(t["tries"])
    st, t2 = server.post("/api/test", dict(game=g["id"], frame=f, you=True, k=4))
    t2 = server.wait_job(t2)
    assert t2["state"] == "done" and t2["source"] == "you", t2.get("error")
    st, gone = server.post("/api/test", dict(game=g["id"], frame=f, job="gonegonegone", **{"try": 0}, k=4))
    gone = server.wait_job(gone)
    assert gone["state"] == "error" and "That try is gone" in gone["error"]


def test_could_you_have_avoided_this_spot(server, games):
    g = usable(games)
    if not g["reviewable"]:
        pytest.skip("no review model for this character")
    f = a_decision(server, g, 0.55)
    st, e = server.post("/api/earlier", dict(game=g["id"], frame=f, k=2))
    assert st == 200
    e = server.wait_job(e, timeout=900)
    if e["state"] == "error":
        assert "another decision" in e["error"] or "couldn't play out" in e["error"], e["error"]
    else:
        assert e["state"] == "done" and e["frame"] == f and e["rows"]
        for r in e["rows"]:
            assert r["frame"] < f and r["n"] == len(r["tries"]) and r["exact"] is True


def test_lab_places_the_fighters_and_continues_a_try(server, games):
    g = usable(games)
    state = server.get(f"/api/game/{g['id']}/state?f=900")[1]
    place = {str(p["port"]): [(-20.0 if p["me"] else 20.0), 0.0, (1 if p["me"] else -1), 30.0] for p in state["players"]}
    st, job = server.post("/api/lab", dict(game=g["id"], at=900, place=place, k=2, horizon=40,
                                           states={str(p["port"]): "stand" for p in state["players"]}))
    assert st == 200
    j = server.wait_job(job)
    assert j["state"] == "done", j.get("error")
    assert len(j["options"]) == 2 and j["frame"] > 900 and j["exact"] is None and j["unsettled"] == []
    st, job2 = server.post("/api/lab", dict(game=g["id"], at=900, place=place, k=2, horizon=20,
                                            from_job=j["id"], from_try=0, frame=j["frame"] + 15))
    j2 = server.wait_job(job2)
    assert j2["state"] == "done", j2.get("error")
    assert j2["frame"] == j["frame"] + 15 and j2["exact"] is True      # continuing a try is sim-exact


# ── library upkeep, settings ─────────────────────────────────────────────────────────────────

def test_rescan_picks_up_new_games(server, games, replay_dir):
    n0 = len(server.get("/api/games?scan=0")[1]["games"])
    new = replay_dir / "Game_29990101T000000.slp"
    shutil.copy(replay_dir / games["plain"]["file"], new)
    try:
        assert server.post("/api/rescan")[1] == dict(ok=True)
        server.wait_scan()
        files = [g["file"] for g in server.get("/api/games?scan=0")[1]["games"]]
        assert len(files) == n0 + 1 and new.name in files
    finally:
        new.unlink()
        server.post("/api/rescan")
        server.wait_scan()
    assert len(server.get("/api/games?scan=0")[1]["games"]) == n0


def test_a_game_deleted_from_the_folder_is_404_after_a_rescan(server, games, replay_dir):
    new = replay_dir / "Game_29990102T000000.slp"
    shutil.copy(replay_dir / games["plain"]["file"], new)
    server.post("/api/rescan")
    server.wait_scan()
    gid = next(g["id"] for g in server.get("/api/games?scan=0")[1]["games"] if g["file"] == new.name)
    assert server.get(f"/api/game/{gid}")[0] == 200
    new.unlink()
    server.post("/api/rescan")
    server.wait_scan()
    assert server.get(f"/api/game/{gid}")[0] == 404


def test_config_changes_and_refusals(server, games, replay_set, replay_dir):
    st, d = server.post("/api/config", dict(replay_dir="/definitely/not/here"))
    assert st == 400 and d["error"] == "That folder doesn't exist."
    st, d = server.post("/api/config", dict(iso=str(replay_dir / games["plain"]["file"])))
    assert st == 400 and "isn't an NTSC 1.02 Melee ISO" in d["error"]
    opp = games["plain"]["opp"]["code"]
    try:
        assert server.post("/api/config", dict(me=opp))[1] == dict(ok=True)
        d = server.get("/api/games?scan=0")[1]
        assert d["me"] == opp and all(g["me"]["code"] == opp for g in d["games"]) and d["games"]
        assert server.get(f"/api/game/{games['plain']['id']}")[1]["me"]["code"] == opp
    finally:
        server.post("/api/config", dict(me=replay_set["me"]))
    assert server.get(f"/api/game/{games['plain']['id']}")[1]["me"]["code"] == replay_set["me"]
    assert json.loads((server.home / "config.json").read_text())["me"] == replay_set["me"]
    assert server.get("/api/status")[1]["replay_dir"] == str(replay_dir)        # the refused folder wasn't kept


def test_a_fresh_install_reports_what_is_missing(make_server, tmp_path):
    empty = tmp_path / "no_replays"
    empty.mkdir()
    s = make_server(empty, None)
    st = s.get("/api/status")[1]
    assert st["me"] is None and st["games"] == 0 and st["replay_dir_exists"] and st["codes"] == []
    assert s.get("/api/games")[1]["games"] == []
    assert s.post("/api/branch", dict(game="x", frame=1))[0] == 404
    assert s.post("/api/patterns", {})[1]["error"] == "No games to look at yet."
    assert s.post("/api/config", dict(replay_dir=str(tmp_path / "gone")))[0] == 400


def test_started_on_the_processor_says_so(make_server, tmp_path):
    empty = tmp_path / "no_replays"
    empty.mkdir()
    s = make_server(empty, None, args=("--device", "cpu"))
    st = s.get("/api/status")[1]
    assert st["device"] == "cpu" and st["gpu"] is False and "processor" in st["device_note"]
    assert "processor" in s.log_text()


# ── review and patterns (last: the review leaves comparisons running in the background) ──────

def test_review_and_its_comparisons(server, games):
    g = usable(games)
    if not g["reviewable"]:
        pytest.skip("no review model for this character")
    st, r = server.post("/api/review", dict(game=g["id"]))
    assert st == 200
    again = server.post("/api/review", dict(game=g["id"]))[1]       # reopened while it runs: the same job
    assert again["id"] == r["id"]
    r = server.wait_job(r, timeout=900)
    assert r["state"] == "done", r.get("error")
    assert len(r["eval"]) > 100 and len(r["points"]) > 20 and r["r2"] is not None
    tagged = [p for p in r["points"] if p["tag"]]
    assert tagged and set(r["compare"]) == {str(p["frame"]) for p in tagged}
    first = r["compare"][str(tagged[0]["frame"])]
    cj = server.wait_job(dict(id=first["job"], state="queued"), timeout=900)
    assert cj["state"] == "done", cj.get("error")
    assert server.post(f"/api/job/{cj['id']}/cancel")[1] == dict(ok=False)      # comparisons are kept
    # a player's own request goes ahead of the remaining comparisons
    t0 = time.time()
    j = branch(server, g, a_decision(server, g, 0.5), k=2, horizon=20)
    assert j["state"] == "done" and time.time() - t0 < 120
    cached = server.post("/api/review", dict(game=g["id"]))[1]
    assert cached["state"] == "done" and len(cached["points"]) == len(r["points"]) and "eval_full" not in cached
    c = cached["compare"][str(tagged[0]["frame"])]
    assert c["state"] == "done" and c["best"] and c["model"] is not None
    assert (server.home / "reviews" / f"{g['id']}.json").is_file()


def test_patterns_report(server, games):
    g = usable(games)
    if not g["reviewable"]:
        pytest.skip("no review model for this character")
    st, p = server.post("/api/patterns", dict(n=1))
    assert st == 200 and p["kind"] == "patterns"
    assert server.post("/api/patterns", dict(n=1))[1]["id"] == p["id"]          # asked twice: one job
    p = server.wait_job(p, timeout=1800)
    assert p["state"] == "done", p.get("error")
    assert p["games"] == 1 and p["decisions"] > 20 and isinstance(p["patterns"], list)
    for f in p["patterns"]:
        assert f["situation"] and f["n"] >= 12 and "rows" not in f and f["examples"]
