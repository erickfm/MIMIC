"""drill/serve.py's pure pieces: device choice, library, game summaries, config, the ISO reader,
value-model loading, the job queue. No sim, no models, no server."""
import json, struct, threading, time
from pathlib import Path

import numpy as np
import pytest

import serve


# ── which device the models go on ────────────────────────────────────────────────────────────

def test_a_small_program_on_the_card_does_not_push_drill_off_it():
    """2026-12-09: a 289 MB headless Chrome made Drill start on the CPU (80 s per request, not 4)."""
    snap = ([(4242, "chrome-headless-shell", 289)], 20000, 3)
    assert serve.choose_device(True, snap) == ("cuda", None)


def test_several_small_programs_do_not_either():
    snap = ([(1, "python3", 1902), (2, "chrome", 554), (3, "chrome", 594), (4, "Xorg", 325)], 18000, 44)
    assert serve.choose_device(True, snap)[0] == "cuda"


def test_training_on_the_card_keeps_drill_off_it_and_says_so():
    dev, note = serve.choose_device(True, ([(7, "python3", 18500), (8, "chrome", 300)], 5000, 99))
    assert dev == "cpu"
    assert "python3" in note and "18.1 GB" in note and "processor" in note and "about a minute" in note


def test_a_full_card_keeps_drill_off_it():
    dev, note = serve.choose_device(True, ([(7, "a", 3000), (8, "b", 3500)], 1500, 10))
    assert dev == "cpu" and "1.5 GB free" in note


def test_no_card_is_said_too():
    dev, note = serve.choose_device(False, None)
    assert dev == "cpu" and "no NVIDIA graphics card" in note


def test_card_without_nvidia_smi_is_used():
    assert serve.choose_device(True, None) == ("cuda", None)


def test_an_empty_card_is_used():
    assert serve.choose_device(True, ([], 24000, 0)) == ("cuda", None)


def test_gpu_snapshot_parses_nvidia_smi(monkeypatch):
    import os

    class R:
        def __init__(self, out):
            self.stdout = out

    def run(cmd, **kw):
        if "--query-compute-apps=pid,used_memory,process_name" in cmd:
            return R(f"{os.getpid()}, 1902, python3\n1378122, 554, /opt/x/chrome-headless-shell --type=gpu-process --a=b\n"
                     "99, [N/A], weird\n")
        return R("18420, 44\n")
    monkeypatch.setattr(serve.subprocess, "run", run)
    apps, free, util = serve.gpu_snapshot()
    assert apps == [(1378122, "chrome-headless-shell", 554), (99, "weird", 0)]   # not Drill itself
    assert (free, util) == (18420, 44)


def test_gpu_snapshot_without_nvidia_smi(monkeypatch):
    def run(cmd, **kw):
        raise FileNotFoundError("nvidia-smi")
    monkeypatch.setattr(serve.subprocess, "run", run)
    assert serve.gpu_snapshot() is None


# ── small helpers ────────────────────────────────────────────────────────────────────────────

def test_norm_code():
    assert serve.norm_code("WAVE＃666") == "WAVE#666"
    assert serve.norm_code("  AB#1 ") == "AB#1"
    assert serve.norm_code("") is None and serve.norm_code(None) is None


def test_gid_is_stable_and_per_path():
    a, b = serve.gid("/x/a.slp"), serve.gid("/x/b.slp")
    assert a == serve.gid(Path("/x/a.slp")) and a != b and len(a) == 16 and a.isalnum()


def test_stretch_of():
    assert serve.stretch_of(0) == 20 and serve.stretch_of(15) == 35
    assert serve.stretch_of(40) == 60 and serve.stretch_of(500) == 60


def test_point_at_picks_the_latest_decision_still_in_reach():
    pts = [dict(frame=100, wait=10), dict(frame=120, wait=5), dict(frame=400, wait=0)]
    assert serve.point_at(pts, 99) is None
    assert serve.point_at(pts, 100)["frame"] == 100
    assert serve.point_at(pts, 119)["frame"] == 100
    assert serve.point_at(pts, 121)["frame"] == 120          # not the earlier, overlapping one
    assert serve.point_at(pts, 154)["frame"] == 120 and serve.point_at(pts, 155) is None
    assert serve.point_at(pts, 429)["frame"] == 400 and serve.point_at(pts, 430) is None
    assert serve.point_at([], 5) is None


def test_v_near():
    ev = [[0, 1.0], [10, 2.0], [20, 3.0]]
    assert serve._v_near(ev, -5) == 1.0 and serve._v_near(ev, 10) == 2.0
    assert serve._v_near(ev, 11) == 3.0 and serve._v_near(ev, 999) == 3.0


def test_situation_words():
    p = dict(came="DAMAGE_HIGH_1", x=0.0, ox=10.0)
    assert serve.situation(p, "Battlefield") == "after getting hit · close"
    assert serve.situation(dict(came="SHIELD_RELEASE", x=0, ox=40), "Battlefield") == "out of shield · mid range"
    assert serve.situation(dict(came="DASHING", x=0, ox=-90), "Final Destination") == "while moving · far apart"
    assert serve.situation(dict(came="FALLING", x=75.0, ox=0), "Battlefield") == "in the air · off stage"
    assert serve.situation(dict(came="FALLING", x=75.0, ox=0), "Final Destination") == "in the air · far apart"
    assert serve.situation(dict(came="EDGE_HANGING", x=-68, ox=0), "Battlefield") == "on the ledge · far apart"
    assert serve.situation(dict(came="NAIR_LANDING", x=0, ox=0), "Battlefield") == "after landing · close"
    assert serve.situation(dict(came="DOWNTILT", x=0, ox=0), "Battlefield") == "after your attack · close"
    assert serve.situation(dict(came="350", x=0, ox=0), "Battlefield") == "after your attack · close"
    assert serve.situation(dict(came=None, x=0, ox=0), "Nowhere") == "standing · close"


def test_reaction_skips_what_the_opponent_was_already_doing():
    import melee
    A = melee.Action
    st = [A.DOWNTILT.value] * 5 + [A.STANDING.value] * 2 + [A.GRAB.value] * 10
    xs = [0.0] * len(st)
    assert serve.reaction("FOX", st, xs, xs) == "grab"
    assert serve.reaction("FOX", [A.STANDING.value] * 10, xs[:10], xs[:10]) == "wait"


# ── games: what can be analysed, and their summaries ─────────────────────────────────────────

def game(**kw):
    g = dict(id="g1", path="/x/Game_1.slp", start="2026-12-08T20:11:13Z", frames=9000, stage="Battlefield",
             version="3.20.0", placement={"0": 0, "1": 1},
             players=[dict(port=0, char="FOX", char_name="Fox", code="AAA#1", name="a"),
                      dict(port=1, char="FALCO", char_name="Falco", code="ME#2", name="b")])
    g.update(kw)
    return g


def test_support_accepts_a_normal_game():
    assert serve.support(game(), "ME#2") is None


def test_support_reasons():
    assert "1v1" in serve.support(game(players=game()["players"] * 2), "ME#2")
    assert serve.support(game(), "OTHER#9") == "You aren't in this game."
    assert "older Slippi" in serve.support(game(version="3.17.9"), "ME#2")
    assert serve.support(game(version="3.18.0"), "ME#2") is None
    pl = game()["players"]
    pl[0] = dict(pl[0], char="POPO", char_name="Ice Climbers")
    assert "Ice Climbers" in serve.support(game(players=pl), "ME#2")
    pl[0] = dict(pl[0], char="KIRBY", char_name="Kirby")
    assert serve.support(game(players=pl), "ME#2") == "No model for Kirby yet."


def test_support_refuses_a_game_that_ended_at_once():
    """A 20-frame game was listed as ready to review (2026-12-09)."""
    assert serve.support(game(frames=20), "ME#2") == "This game is too short to review."
    assert serve.support(game(frames=None), "ME#2") == "This game is too short to review."
    assert serve.support(game(frames=serve.MIN_FRAMES), "ME#2") is None


def test_summary_result_and_sides(monkeypatch):
    monkeypatch.setattr(serve, "value_path", lambda c: Path("/v.pt") if c == "FALCO" else None)
    s = serve.summary(game(), "ME#2")
    assert s["me"]["char"] == "FALCO" and s["opp"]["char"] == "FOX"
    assert s["result"] == "loss" and s["unsupported"] is None and s["reviewable"] is True
    assert s["file"] == "Game_1.slp" and "sim_note" not in s
    assert serve.summary(game(placement={0: 1, 1: 0}), "ME#2")["result"] == "win"      # int keys too
    assert serve.summary(game(placement={}), "ME#2")["result"] is None
    s = serve.summary(game(), "AAA#1")
    assert s["me"]["char"] == "FOX" and s["result"] == "win" and s["reviewable"] is False


def test_summary_of_someone_elses_game():
    s = serve.summary(game(), "NOBODY#0")
    assert s["me"] is None and s["opp"] is None and s["result"] is None
    assert s["unsupported"] == "You aren't in this game."


def test_summary_sim_note_only_when_asked(monkeypatch):
    monkeypatch.setattr(serve, "sim_note", lambda path=None: "needs a newer sim" if path else None)
    assert serve.summary(game(), "ME#2", sim=True)["sim_note"] == "needs a newer sim"


def test_real_outcome_counts_damage_and_stocks():
    n = 100
    frames = np.arange(-123, -123 + n)
    pct, opct = np.zeros(n, np.float32), np.zeros(n, np.float32)
    opct[40:] = 12.0
    opct[60:] = 0.0          # the opponent died (percent back to 0 is not healing)
    pct[50:] = 7.5
    stk, ostk = np.full(n, 4), np.full(n, 4)
    ostk[60:] = 3
    an = dict(me=dict(char="FOX"), _arrays=dict(frames=frames, st=np.full(n, 14), x=np.zeros(n), ox=np.zeros(n),
                                                 pct=pct, opct=opct, stk=stk, ostk=ostk))
    out = serve.real_outcome(an, int(frames[30]), 50)
    assert out == dict(label="wait", dealt=12.0, taken=7.5, stocks_taken=1, stocks_lost=0)
    assert serve.real_outcome(an, int(frames[95]), 500)["dealt"] == 0.0      # runs off the end


# ── config ───────────────────────────────────────────────────────────────────────────────────

def test_config_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "HOME", tmp_path / "h")
    monkeypatch.setattr(serve, "CONFIG", tmp_path / "h" / "config.json")
    monkeypatch.setattr(serve, "default_replay_dir", lambda: "/default/Slippi")
    assert serve.load_config() == dict(replay_dir="/default/Slippi", me=None)
    serve.save_config(dict(replay_dir="/r", me="ME#2", iso="/m.iso"))
    assert serve.load_config() == dict(replay_dir="/r", me="ME#2", iso="/m.iso")


def test_a_broken_config_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "CONFIG", tmp_path / "config.json")
    monkeypatch.setattr(serve, "default_replay_dir", lambda: "/d")
    (tmp_path / "config.json").write_text("{not json")
    assert serve.load_config() == dict(replay_dir="/d", me=None)


def test_data_folder_is_the_tests_own():
    """conftest points COACH_HOME at a temp folder before serve is imported."""
    import tempfile
    assert "mimic-coach" not in str(serve.HOME) and str(serve.HOME).startswith(tempfile.gettempdir())
    assert serve.CONFIG.parent == serve.HOME


def test_default_replay_dir_prefers_slippi_launchers(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "slippi_launcher_settings", lambda: dict(rootSlpPath=str(tmp_path)))
    assert serve.default_replay_dir() == str(tmp_path)
    monkeypatch.setattr(serve, "slippi_launcher_settings", lambda: dict(rootSlpPath=str(tmp_path / "gone")))
    assert serve.default_replay_dir().endswith("Slippi")


# ── the ISO reader ───────────────────────────────────────────────────────────────────────────

def make_iso(path, game_id=b"GALE01", version=2, files=(("PlFx.dat", b"fox-data"), ("GmPause.usd", b"pause"))):
    dol_off, fst_off = 0x500, 0x800
    names = b"".join(n.encode() + b"\0" for n, _ in files)
    n = len(files) + 1
    data_off = 0x1000
    entries, blobs, pos, name_off = [struct.pack(">III", 1 << 24, 0, n)], b"", data_off, 0
    for name, body in files:
        entries.append(struct.pack(">III", name_off, pos, len(body)))
        name_off += len(name) + 1
        blobs += body
        pos += len(body)
    fst = b"".join(entries) + names
    head = bytearray(0x440)
    head[:6] = game_id
    head[7] = version
    struct.pack_into(">III", head, 0x420, dol_off, fst_off, len(fst))
    dol = bytearray(0xE0)
    struct.pack_into(">I", dol, 0, 0x100)        # one section at 0x100 ...
    struct.pack_into(">I", dol, 0x90, 0x40)      # ... 0x40 long -> the dol is 0x140 bytes
    img = bytearray(data_off + len(blobs))
    img[:0x440] = head
    img[dol_off:dol_off + 0xE0] = dol
    img[fst_off:fst_off + len(fst)] = fst
    img[data_off:] = blobs
    Path(path).write_bytes(bytes(img))
    return str(path)


def test_iso_lists_and_reads_files(tmp_path):
    iso = serve.Iso(make_iso(tmp_path / "m.iso"))
    assert iso.read("PlFx.dat") == b"fox-data" and iso.read("GmPause.usd") == b"pause"
    assert iso.files["main.dol"] == iso.files["Start.dol"] == (0x500, 0x140)
    assert set(iso.files) == {"PlFx.dat", "GmPause.usd", "main.dol", "Start.dol"}


def test_iso_refuses_other_discs(tmp_path):
    with pytest.raises(ValueError, match="not an NTSC Melee disc"):
        serve.Iso(make_iso(tmp_path / "a.iso", game_id=b"GALP01"))
    with pytest.raises(ValueError, match="1.00"):
        serve.Iso(make_iso(tmp_path / "b.iso", version=0))


def test_find_iso_order_and_bad_files(tmp_path, monkeypatch):
    good, bad = make_iso(tmp_path / "good.iso"), make_iso(tmp_path / "bad.iso", version=1)
    monkeypatch.setattr(serve, "ROOT", tmp_path / "norepo")
    monkeypatch.setattr(serve, "slippi_launcher_settings", lambda: dict(isoPath=good))
    iso, src, path = serve.find_iso(dict(iso=None))
    assert iso is not None and (src, path) == ("Slippi Launcher", good)
    iso, src, path = serve.find_iso(dict(iso=good))
    assert src == "your setting"
    iso, src, path = serve.find_iso(dict(iso=bad))          # a bad setting falls through to the next
    assert iso is not None and src == "Slippi Launcher"
    monkeypatch.setattr(serve, "slippi_launcher_settings", lambda: {})
    assert serve.find_iso(dict(iso=bad)) == (None, "your setting", bad)
    assert serve.find_iso({}) == (None, None, None)


# ── value models ─────────────────────────────────────────────────────────────────────────────

class FakeValue:
    made = {}

    def __init__(self, path, device):
        self.policy, self.policy_sha1 = self.made["policy"], self.made["sha"]


@pytest.fixture
def value_env(tmp_path, monkeypatch):
    import value
    pol = tmp_path / "pol"
    pol.mkdir()
    (pol / "model.pt").write_bytes(b"weights-1")
    monkeypatch.setattr(value, "Value", FakeValue)
    monkeypatch.setattr(serve, "value_path", lambda c: tmp_path / "v.pt")
    monkeypatch.setattr(serve, "policy_dir", lambda c: str(pol))
    monkeypatch.setattr(serve, "_SHA", {})
    return pol


def test_value_model_is_used_when_its_policy_matches_by_content(value_env):
    from value import file_sha1
    FakeValue.made = dict(policy="/elsewhere/on/another/machine", sha=file_sha1(value_env / "model.pt"))
    assert isinstance(serve.load_value("FOX", "cpu"), FakeValue)


def test_value_model_trained_on_another_policy_is_not_used(value_env, capsys):
    FakeValue.made = dict(policy=str(value_env), sha="0" * 40)
    assert serve.load_value("FOX", "cpu") is None
    assert "not used" in capsys.readouterr().out


def test_value_model_without_a_hash_is_matched_by_folder(value_env, tmp_path):
    FakeValue.made = dict(policy=str(value_env), sha=None)
    assert isinstance(serve.load_value("FOX", "cpu"), FakeValue)
    FakeValue.made = dict(policy=str(tmp_path / "other"), sha=None)
    assert serve.load_value("FOX", "cpu") is None


def test_no_value_model(monkeypatch):
    monkeypatch.setattr(serve, "value_path", lambda c: None)
    assert serve.load_value("KIRBY", "cpu") is None


def test_policy_sha1_follows_the_file(value_env):
    a = serve.policy_sha1(str(value_env))
    assert a == serve.policy_sha1(str(value_env))
    time.sleep(0.01)
    (value_env / "model.pt").write_bytes(b"weights-2")
    assert serve.policy_sha1(str(value_env)) != a


def test_file_sha1(tmp_path):
    import hashlib
    from value import file_sha1
    p = tmp_path / "f"
    p.write_bytes(b"abc" * 500000)
    assert file_sha1(p) == hashlib.sha1(b"abc" * 500000).hexdigest()


def test_score_is_damage_plus_40_a_stock():
    from value import score
    assert score(np.array([10.0, 4.0, 1.0, 0.0])) == 46.0
    assert score(np.array([[0.0, 5.0, 0.0, 1.0], [3.0, 0.0, 0.0, 0.0]])).tolist() == [-45.0, 3.0]


def test_value_path_looks_in_both_places(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "ROOT", tmp_path)
    monkeypatch.setattr(serve, "COACH_HF", tmp_path / "hf")
    assert serve.value_path("FOX") is None
    (tmp_path / "hf" / "fox").mkdir(parents=True)
    (tmp_path / "hf" / "fox" / "value.pt").write_bytes(b"x")
    assert serve.value_path("FOX") == tmp_path / "hf" / "fox" / "value.pt"
    (tmp_path / "data" / "coach_rank").mkdir(parents=True)
    (tmp_path / "data" / "coach_rank" / "value_fox.pt").write_bytes(b"x")
    assert serve.value_path("FOX") == tmp_path / "data" / "coach_rank" / "value_fox.pt"


def test_every_policy_this_checkout_names_is_a_real_folder_or_downloadable():
    for char, rel in serve.POLICY.items():
        assert isinstance(rel, str) and not rel.startswith("/"), char
    assert {"FOX", "FALCO", "MARTH"} <= set(serve.POLICY)


def test_own_model_needs_the_player_and_the_file(monkeypatch, tmp_path):
    monkeypatch.setattr(serve, "ROOT", tmp_path)
    monkeypatch.setattr(serve, "PLAYER_MODELS", {"AB#1": {"FOX": "pm/fox"}})
    assert serve.own_model(dict(code="AB#1", char="FOX")) is None          # no file yet
    (tmp_path / "pm" / "fox").mkdir(parents=True)
    (tmp_path / "pm" / "fox" / "model.pt").write_bytes(b"x")
    assert serve.own_model(dict(code="AB#1", char="FOX")) == str(tmp_path / "pm" / "fox")
    assert serve.own_model(dict(code="AB#1", char="FALCO")) is None
    assert serve.own_model(dict(code=None, char="FOX")) is None


# ── the job queue ────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def jobs(monkeypatch):
    """A Jobs whose worker thread never starts: what is queued stays queued."""
    class NoThread:
        def __init__(self, *a, **kw):
            pass

        def start(self):
            pass
    monkeypatch.setattr(serve.threading, "Thread", NoThread)
    j = serve.Jobs("cpu")
    monkeypatch.undo()
    return j


G = dict(id="g1")


def test_submit_queues_the_players_requests_ahead_of_review_comparisons(jobs):
    a = jobs.submit("branch", G, None, frame=1, review="r1")
    b = jobs.submit("branch", G, None, frame=2)
    c = jobs.submit("test", G, None, frame=3)
    assert a["state"] == b["state"] == "queued" and len({a["id"], b["id"], c["id"]}) == 3
    assert jobs.urgent()
    order = [jobs.q.get_nowait()[2] for _ in range(3)]
    assert order == [b["id"], c["id"], a["id"]]
    assert not jobs.urgent()


def test_cancel_a_queued_request(jobs):
    j = jobs.submit("branch", G, None, frame=1)
    assert jobs.cancel(j["id"]) is True
    assert j["state"] == "cancelled" and j["cancel"] is True
    assert jobs.cancel(j["id"]) is False and jobs.cancel("nope") is False


def test_reviews_and_their_comparisons_are_not_cancelled(jobs):
    r = jobs.submit("review", G, None)
    c = jobs.submit("branch", G, None, frame=1, review=r["id"])
    p = jobs.submit("patterns", G, None)
    assert not jobs.cancel(r["id"]) and not jobs.cancel(c["id"]) and not jobs.cancel(p["id"])
    assert r["state"] == c["state"] == "queued"


def test_a_cancelled_job_never_runs_and_leaves_nothing(jobs, tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "HOME", tmp_path)
    j = jobs.submit("branch", G, None, frame=1)
    (tmp_path / "branches" / j["id"]).mkdir(parents=True)
    jobs.cancel(j["id"])
    jobs.run_job(*jobs.q.get_nowait()[2:])          # the worker picks it up later
    assert j["state"] == "cancelled" and not (tmp_path / "branches" / j["id"]).exists()


def test_progress_callback_records_and_stops_a_cancelled_run(jobs):
    j = jobs.submit("branch", G, None, frame=1)
    cb = jobs.progress(j)
    cb(0.25)
    assert j["progress"] == 0.25
    jobs.progress(j, lambda f: f / 2)(0.5)
    assert j["progress"] == 0.25
    j["cancel"] = True
    with pytest.raises(serve.Cancelled):
        cb(0.5)


def test_jobs_wait_while_someone_plays_live(jobs):
    j = jobs.submit("branch", G, None, frame=1)
    playing = [True]
    jobs.live_active = lambda: playing[0]
    done = threading.Event()
    t = threading.Thread(target=lambda: (jobs.hold_for_live(j), done.set()))
    t.start()
    assert not done.wait(0.3)                       # held
    playing[0] = False
    assert done.wait(2)
    t.join()


def test_a_held_job_can_still_be_cancelled(jobs):
    j = jobs.submit("branch", G, None, frame=1)
    jobs.live_active = lambda: True
    done = threading.Event()
    t = threading.Thread(target=lambda: (jobs.hold_for_live(j), done.set()))
    t.start()
    assert not done.wait(0.2)
    j["cancel"] = True
    assert done.wait(2)
    t.join()


def test_a_failed_job_says_why(jobs, monkeypatch, capsys):
    import branch

    class Boom:
        def __init__(self, *a, **kw):
            raise RuntimeError("no simulator here")
    monkeypatch.setattr(branch, "Brancher", Boom)
    j = jobs.submit("branch", G, None, frame=1)
    jobs.run_job(*jobs.q.get_nowait()[2:])
    assert j["state"] == "error" and j["error"] == "no simulator here"
    capsys.readouterr()


def test_review_key_changes_with_player_value_and_policies(jobs, monkeypatch, tmp_path):
    v = tmp_path / "v.pt"
    v.write_bytes(b"1")
    monkeypatch.setattr(serve, "value_path", lambda c: v)
    monkeypatch.setattr(serve, "policy_dir", lambda c: str(tmp_path / c))
    monkeypatch.setattr(serve, "own_model", lambda p: None)
    an = dict(me=dict(char="FALCO", code="ME#2"), opp=dict(char="FOX", code="AAA#1"))
    k1 = jobs._review_key(an)
    assert k1 == jobs._review_key(an)
    assert jobs._review_key(dict(an, me=dict(char="FALCO", code="X#1"))) != k1
    monkeypatch.setattr(serve, "policy_dir", lambda c: str(tmp_path / "new" / c))
    assert jobs._review_key(an) != k1


def test_saved_review_round_trip_and_staleness(jobs, monkeypatch, tmp_path):
    monkeypatch.setattr(serve, "HOME", tmp_path)
    monkeypatch.setattr(jobs, "_review_key", lambda an: dict(ver=2, me=an["me"]["code"]))
    an, g = dict(me=dict(code="ME#2")), dict(id="g9")
    jobs.reviews["g9"] = dict(state="done", points=[], compare={"10": dict(state="done", model=1.0),
                                                                 "20": dict(state="queued", job="j1")})
    jobs.save_review(g, an)
    jobs.reviews.clear()
    assert jobs.have_review(g, an)
    assert list(jobs.reviews["g9"]["compare"]) == ["10"]        # an unfinished comparison is asked again
    jobs.reviews.clear()
    assert not jobs.have_review(g, dict(me=dict(code="OTHER#1")))   # another player's: not reused
    assert not jobs.have_review(dict(id="never"), an)


def test_downloading_records_progress_and_errors(tmp_path):
    serve.DOWNLOADS.clear()
    assert serve.downloading("k1", "a model", tmp_path, lambda: 7) == 7
    assert serve.DOWNLOADS["k1"]["state"] == "done"
    with pytest.raises(OSError):
        serve.downloading("k2", "a model", tmp_path, lambda: (_ for _ in ()).throw(OSError("offline")))
    assert serve.DOWNLOADS["k2"]["state"] == "error" and serve.DOWNLOADS["k2"]["error"] == "offline"
    (tmp_path / "f").write_bytes(b"12345")
    assert serve.folder_bytes(tmp_path) == 5 and serve.folder_bytes(tmp_path / "missing") == 0
    serve.DOWNLOADS.clear()


# ── the library, on real replays ─────────────────────────────────────────────────────────────

def wait_scan(lib, timeout=60):
    t = time.time()
    while lib.scanning and time.time() - t < timeout:
        time.sleep(0.05)
    assert not lib.scanning


@pytest.mark.replays
def test_library_scan_reads_headers_and_caches_them(replay_dir, replay_set, tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "HOME", tmp_path)
    lib = serve.Library()
    (replay_dir / "junk.slp").write_bytes(b"not a replay")
    try:
        lib.rescan(str(replay_dir))
        assert lib.scanning                              # set before rescan() returns
        wait_scan(lib)
    finally:
        (replay_dir / "junk.slp").unlink()
    names = {Path(g["path"]).name for g in lib.games}
    assert names == {Path(p).name for k, p in replay_set.items() if k != "me" and p}     # junk left out
    g = lib.games[0]
    assert g["id"] == serve.gid(g["path"]) and lib.by_id[g["id"]] is g
    assert len(g["players"]) == 2 and {p["code"] for p in g["players"]} >= {replay_set["me"]}
    assert g["frames"] > 3000 and g["version"].count(".") == 2 and g["stage"]
    starts = [x["start"] for x in lib.games]
    assert starts == sorted(starts, reverse=True)        # newest first
    assert lib.codes()[0][0] == replay_set["me"]
    assert json.loads((tmp_path / "library.json").read_text())      # the header cache is kept
    assert serve.summary(g, replay_set["me"])["unsupported"] is None


@pytest.mark.replays
def test_a_rescan_asked_for_during_a_scan_runs_after_it(replay_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "HOME", tmp_path)
    lib = serve.Library()
    empty = tmp_path / "empty"
    empty.mkdir()
    lib.rescan(str(replay_dir))
    lib.rescan(str(empty))                               # while the first is running
    wait_scan(lib)
    assert lib.scanned_dir == str(empty) and lib.games == []


@pytest.mark.replays
@pytest.mark.parametrize("keep", [0, 1])
def test_only_player_strips_the_other_side(replay_set, tmp_path, keep):
    from peppi_py import read_slippi
    data = Path(replay_set["plain"]).read_bytes()
    g = read_slippi(replay_set["plain"])
    assert [int(p.port) for p in g.start.players] == [0, 1]      # (peppi lists only the players present)
    out = serve.only_player(data, keep)
    assert len(out) < len(data)
    (tmp_path / "one.slp").write_bytes(out)
    g1 = read_slippi(str(tmp_path / "one.slp"))
    assert [int(p.port) for p in g1.start.players] == [keep]
    assert len(np.asarray(g1.frames.id)) == len(np.asarray(g.frames.id))
    assert g1.start.players[0].character == g.start.players[keep].character


@pytest.mark.replays
def test_analyse_and_game_state(replay_set, replay_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "HOME", tmp_path)
    monkeypatch.setattr(serve, "_game_cache", {})
    lib = serve.Library()
    lib.rescan(str(replay_dir))
    wait_scan(lib)
    g = next(x for x in lib.games if Path(x["path"]).name == Path(replay_set["plain"]).name)
    an = serve.analyse(g, replay_set["me"])
    assert an["first"] == -123 and an["last"] == g["frames"] and an["me"]["code"] == replay_set["me"]
    assert len(an["points"]) > 20 and all(p["frame"] >= 0 and p["did"] for p in an["points"])
    assert [p["frame"] for p in an["points"]] == sorted(p["frame"] for p in an["points"])
    n = an["last"] - an["first"] + 1
    assert all(len(an["series"][k]) == n for k in ("me_pct", "opp_pct", "me_stocks", "opp_stocks"))
    assert serve.analyse(g, replay_set["me"]) is an                      # cached
    st = serve.game_state(g, replay_set["me"], 600)
    assert st["frame"] == 600 and len(st["players"]) == 2 and sum(p["me"] for p in st["players"]) == 1
    assert all(p["facing"] in (1, -1) for p in st["players"])
    assert serve.game_state(g, replay_set["me"], 10 ** 6)["frame"] == an["last"]     # clamped to the game
    assert serve.game_state(g, replay_set["me"], -10 ** 6)["frame"] == -123
