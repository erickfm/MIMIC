"""Shared fixtures for Drill's tests (see README.md in this folder).

Nothing here touches the player's own Drill: servers run on a free port with a temporary COACH_HOME
and copies of a few replays.
"""
import json, os, shutil, signal, subprocess, sys, tempfile, time, urllib.error, urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# serve.py fixes its data folder when it is imported: point it at a throwaway one first, so no unit
# test can read or write the player's ~/.cache/mimic-coach
_HOME = tempfile.mkdtemp(prefix="drill_test_home_")
os.environ["COACH_HOME"] = _HOME
os.environ.pop("DRILL_HOME", None)
for p in (ROOT, ROOT / "tools", ROOT / "drill"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

REPLAYS = Path(os.environ.get("DRILL_TEST_REPLAYS") or Path.home() / "Slippi")


def pytest_configure(config):
    for m in ("slow: takes more than a few seconds (starts a server, runs the sim or the models)",
              "sim: needs the native sim build (sim/, or DRILL_SIM_EXE) and melee.iso",
              "replays: needs the player's Slippi replays (~/Slippi, or DRILL_TEST_REPLAYS)",
              "ui: drives the page in a headless browser"):
        config.addinivalue_line("markers", m)


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_HOME, ignore_errors=True)


# ── synthetic .slp pieces ────────────────────────────────────────────────────────────────────

def make_slp(seeds, extra=b""):
    """A .slp holding only Frame Start events: [(frame, seed), ...] (enough for drill/seeds.py)."""
    import struct
    raw = bytes([0x35, 4, 0x3A, 0, 12])
    for f, s in seeds:
        raw += bytes([0x3A]) + struct.pack(">iII", f, s & 0xFFFFFFFF, 0)
    raw += extra
    return b"{U\x03raw[$U#l" + struct.pack(">I", len(raw)) + raw + b"U\x08metadata{}}"


@pytest.fixture
def slp_file(tmp_path):
    def write(seeds, name="g.slp"):
        p = tmp_path / name
        p.write_bytes(make_slp(seeds))
        return str(p)
    return write


# ── real replays ─────────────────────────────────────────────────────────────────────────────

def _pick_replays():
    """{me, plain, plain2, hashed, jumps}: 1v1 online games of the most common player in the
    newest replays, by the kind of random seeds they hold (drill/seeds.py). Missing kinds are None."""
    from peppi_py import read_slippi
    from seeds import Seeds
    from serve import POLICY, norm_code
    from sim_play import EXT_TO_MELEE
    files = sorted(REPLAYS.rglob("*.slp"), key=lambda p: p.name, reverse=True)[:600]
    heads = []
    for p in files:
        try:
            g = read_slippi(str(p), skip_frames=True)
        except Exception:
            continue
        pl = [x for x in g.start.players if x]
        codes = [norm_code(x.netplay.code) if x.netplay else None for x in pl]
        if len(pl) != 2 or not all(codes) or tuple(g.start.slippi.version[:3]) < (3, 18, 0):
            continue
        if any(EXT_TO_MELEE.get(x.character) not in POLICY for x in pl):
            continue
        if ((g.metadata or {}).get("lastFrame") or 0) < 3600:
            continue
        heads.append((p, codes))
    if not heads:
        return None
    import collections
    me = collections.Counter(c for _, cs in heads for c in cs).most_common(1)[0][0]
    out = dict(me=me, plain=None, plain2=None, hashed=None, jumps=None)
    for p, cs in heads:
        if me not in cs:
            continue
        try:
            s = Seeds.of(str(p))
        except Exception:
            continue
        kind = {"online": "plain", "hashed": "hashed", "jumps": "jumps"}.get(s.rule)
        if kind == "plain" and out["plain"] and not out["plain2"]:
            kind = "plain2"
        if kind and not out[kind]:
            out[kind] = str(p)
        if all(out.values()):
            break
    return out


@pytest.fixture(scope="session")
def replay_set(request):
    key = "drill/replays-v1"
    newest = max((p.name for p in REPLAYS.rglob("*.slp")), default=None) if REPLAYS.is_dir() else None
    cache = getattr(request.config, "cache", None)      # (absent with -p no:cacheprovider)
    hit = cache.get(key, None) if cache else None
    if hit and hit.get("dir") == str(REPLAYS) and hit.get("newest") == newest and \
            all(v is None or k == "me" or Path(v).is_file() for k, v in hit["set"].items()):
        rs = hit["set"]
    else:
        rs = _pick_replays() if newest else None
        if cache:
            cache.set(key, dict(dir=str(REPLAYS), newest=newest, set=rs))
    if not rs or not rs.get("plain"):
        pytest.skip(f"no usable online 1v1 replays under {REPLAYS}")
    return rs


# ── the sim ──────────────────────────────────────────────────────────────────────────────────

def sim_exe():
    from rlvr.sim.melee_sim import DEFAULT_EXE
    return Path(DEFAULT_EXE)


def have_sim():
    return sim_exe().is_file() and (ROOT / "melee.iso").exists()


def sim_takes_seeds():
    from rlvr.sim.melee_sim import has_frame_seeds
    return has_frame_seeds()


@pytest.fixture(scope="session")
def need_sim():
    if not have_sim():
        pytest.skip("no native sim build or melee.iso (bash tools/build_native_sim.sh)")


@pytest.fixture(scope="session")
def need_new_sim(need_sim):
    if not sim_takes_seeds():
        pytest.skip("this sim build predates per-frame seeds: bash tools/build_native_sim.sh "
                    "(or point DRILL_SIM_EXE at a newer build)")


# ── a private Drill server ───────────────────────────────────────────────────────────────────

class Server:
    def __init__(self, home, replay_dir, me, args=(), env=None):
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        if replay_dir is not None:
            (self.home / "config.json").write_text(json.dumps(dict(replay_dir=str(replay_dir), me=me)))
        self.log = self.home / "server.log"
        # HF_HUB_OFFLINE: a fresh home would otherwise fetch the model list (and review models this
        # checkout lacks) from Hugging Face on every start; the tests use the models already here
        # DRILL_GRADE=0: no background grading of practice situations (it would run beside the tests)
        e = dict(os.environ, COACH_HOME=str(self.home), HF_HUB_OFFLINE="1", DRILL_GRADE="0", **(env or {}))
        e.pop("DRILL_HOME", None)
        dev = os.environ.get("DRILL_TEST_DEVICE")
        # DRILL_TEST_ROOT: start another checkout's server (to see a test fail on the code before a fix)
        root = Path(os.environ.get("DRILL_TEST_ROOT") or ROOT)
        self.proc = subprocess.Popen(
            [sys.executable, str(root / "drill" / "serve.py"), "--port", "0", "--scripted-player",
             *(["--device", dev] if dev and "--device" not in args else []), *args],
            cwd=root, env=e, stdout=open(self.log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
        self.port = None
        t0 = time.time()
        while time.time() - t0 < 120:
            if self.proc.poll() is not None:
                raise RuntimeError(f"the server exited:\n{self.log.read_text()[-2000:]}")
            for line in self.log.read_text().splitlines():
                if line.startswith("Drill is running") and "localhost:" in line:
                    self.port = int(line.split("localhost:")[1].split()[0])
            if self.port:
                break
            time.sleep(0.2)
        if not self.port:
            self.stop()
            raise RuntimeError("the server didn't start in 120 s")
        self.wait_scan()

    # HTTP
    def call(self, path, body=None, raw=False, timeout=180, method=None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method=method,
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"} if body is not None else {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = r.read()
                return r.status, (d if raw else json.loads(d))
        except urllib.error.HTTPError as err:
            d = err.read()
            try:
                return err.code, json.loads(d)
            except Exception:
                return err.code, d

    def get(self, path, **kw):
        return self.call(path, **kw)

    def post(self, path, body=None, **kw):
        return self.call(path, body if body is not None else {}, **kw)

    def wait_scan(self, timeout=120):
        t0 = time.time()
        while time.time() - t0 < timeout:
            st = self.get("/api/status")[1]
            if not st["scanning"]:
                return st
            time.sleep(0.2)
        raise RuntimeError("the library scan didn't finish")

    def wait_job(self, job, timeout=600, until=("done", "error", "cancelled")):
        t0 = time.time()
        while job.get("state") not in until and time.time() - t0 < timeout:
            time.sleep(0.15)
            job = self.get(f"/api/job/{job['id']}")[1]
        return job

    def wait_live(self, sid, states, timeout=120):
        t0 = time.time()
        while time.time() - t0 < timeout:
            st = self.get(f"/api/live/{sid}")[1]
            if st.get("state") in states:
                return st
            time.sleep(0.1)
        raise AssertionError(f"live session stayed {st.get('state')!r}, wanted one of {states}")

    def games(self):
        return {g["file"]: g for g in self.get("/api/games")[1]["games"]}

    def log_text(self):
        return self.log.read_text()

    def stop(self):
        if self.proc.poll() is None:
            try:   # its own process group: the sims it started go with it
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()


@pytest.fixture(scope="session")
def replay_dir(replay_set, tmp_path_factory):
    """Copies of the picked games in a folder of their own."""
    d = tmp_path_factory.mktemp("replays")
    for k, p in replay_set.items():
        if k != "me" and p:
            shutil.copy(p, d / Path(p).name)
    return d


@pytest.fixture(scope="session")
def server(replay_set, replay_dir, tmp_path_factory, need_sim):
    """One server for the session's API tests."""
    s = Server(tmp_path_factory.mktemp("home"), replay_dir, replay_set["me"])
    yield s
    s.stop()


@pytest.fixture
def make_server(tmp_path_factory):
    """Start more servers (their own home each); all stopped at the end of the test."""
    made = []

    def make(replay_dir=None, me=None, args=(), env=None):
        s = Server(tmp_path_factory.mktemp("home"), replay_dir, me, args, env)
        made.append(s)
        return s
    yield make
    for s in made:
        s.stop()


@pytest.fixture(scope="session")
def games(server, replay_set):
    """{kind: the server's summary of that game} for the kinds that were found."""
    by_file = server.games()
    return {k: by_file[Path(p).name] for k, p in replay_set.items() if k != "me" and p and Path(p).name in by_file}
