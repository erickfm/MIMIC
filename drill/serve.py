#!/usr/bin/env python3
"""Drill's server: serves the web app (drill/web) and its API, runs branches.

  python3 drill/serve.py            # then open http://localhost:8765

The browser draws everything (the replay viewer reads the player's own game files, which never
leave the browser). This server reads the replay folder, finds decision points, and runs the
native sim + models to branch from a game (drill/branch.py). Nothing here sends game
files anywhere.
"""
import argparse, collections, hashlib, json, mimetypes, os, queue, re, shutil, subprocess, sys, threading, time, traceback, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools", Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

WEB = Path(__file__).with_name("web")
# everything the server writes goes here (the program's own folder may be read-only); DRILL_HOME is
# the same setting under the app's name. The folder name stays mimic-coach so existing installs keep
# their reviews and models.
HOME = Path(os.environ.get("COACH_HOME") or os.environ.get("DRILL_HOME") or Path.home() / ".cache" / "mimic-coach")
CONFIG = HOME / "config.json"
STAGES = {2: "Fountain of Dreams", 3: "Pokémon Stadium", 8: "Yoshi's Story", 28: "Dream Land",
          31: "Battlefield", 32: "Final Destination"}
EXT_NAME = {0: "Captain Falcon", 1: "Donkey Kong", 2: "Fox", 3: "Mr. Game & Watch", 4: "Kirby", 5: "Bowser",
            6: "Link", 7: "Luigi", 8: "Mario", 9: "Marth", 10: "Mewtwo", 11: "Ness", 12: "Peach", 13: "Pikachu",
            14: "Ice Climbers", 15: "Jigglypuff", 16: "Samus", 17: "Yoshi", 18: "Zelda", 19: "Sheik", 20: "Falco",
            21: "Young Link", 22: "Dr. Mario", 23: "Roy", 24: "Pichu", 25: "Ganondorf"}
# The policy that plays each character in branches: BC on master replays ("what a master would do").
POLICY = {"FALCO": "hf_eval/falco", "FOX": "runs/fox-M-bc2-mlr01-s1/policy", "LUIGI": "hf_eval/luigi",
          "CPTFALCON": "hf_eval/cptfalcon", "MARTH": "hf_eval/marth", "SHEIK": "hf_eval/sheik",
          "JIGGLYPUFF": "hf_eval/puff", "PEACH": "hf_eval/peach", "SAMUS": "hf_eval/samus",
          "PIKACHU": "hf_eval/pikachu", "YOSHI": "hf_eval/yoshi", "GANONDORF": "hf_eval/ganondorf",
          "DOC": "hf_eval/doc", "MARIO": "hf_eval/mario", "LINK": "hf_eval/link", "YLINK": "hf_eval/ylink",
          "ROY": "hf_eval/roy", "DK": "hf_eval/dk", "BOWSER": "hf_eval/bowser", "NESS": "hf_eval/ness",
          "MEWTWO": "hf_eval/mewtwo", "GAMEANDWATCH": "hf_eval/gameandwatch"}
# drill/policies.json, when present, overrides POLICY ({char: path under the repo}): written by
# drill/after_queue.py to switch Drill to RL policies once their value models are retrained
_POLICY_FILE = ROOT / "drill" / "policies.json"
if _POLICY_FILE.is_file():
    POLICY.update(json.loads(_POLICY_FILE.read_text()))
HF_REPO = "erickfm/MIMIC"
HF_DIR = {"FOX": "fox"}   # otherwise the local hf_eval/<name> folder's name


# The coach's own models on Hugging Face (drill/upload_coach.py): coach/manifest.json lists the
# characters; coach/<char>/policy/ is the policy the coach uses and coach/<char>/value.pt its value model.
COACH_HF = HOME / "models" / "coach"
_MANIFEST = None


# model downloads, for /api/models: {key: {what, state (downloading/done/error), folder, started, error}}
DOWNLOADS = {}


def downloading(key, what, folder, fn):
    """Run a Hugging Face download, recording it in DOWNLOADS (bytes come from the folder's size)."""
    d = DOWNLOADS[key] = dict(what=what, state="downloading", folder=str(folder), started=time.time(), error=None)
    try:
        out = fn()
        d.update(state="done", finished=time.time())
        return out
    except Exception as e:
        d.update(state="error", error=str(e)[:300])
        raise


def folder_bytes(folder):
    try:
        return sum(f.stat().st_size for f in Path(folder).rglob("*") if f.is_file())
    except OSError:
        return 0


def coach_manifest():
    """The coach models on Hugging Face ({char: {...}}), {} when offline or not uploaded yet."""
    global _MANIFEST
    if _MANIFEST is None:
        f = COACH_HF / "manifest.json"
        try:   # the current one (models may have been updated), else the last one fetched
            from huggingface_hub import hf_hub_download
            downloading("manifest", "the list of models", COACH_HF,
                        lambda: hf_hub_download(HF_REPO, "coach/manifest.json", local_dir=str(COACH_HF.parent)))
        except Exception:
            pass
        try:
            _MANIFEST = json.loads(f.read_text())
        except Exception:
            _MANIFEST = {}
    return _MANIFEST


def sync_coach_values():
    """Fetch the value models this machine didn't train itself, or their updates (each is under 1 MB;
    an unchanged one costs one request); run in the background."""
    for char in coach_manifest():
        local = ROOT / "data" / "coach_rank" / f"value_{char.lower()}.pt"
        if not local.is_file():
            try:
                from huggingface_hub import hf_hub_download
                downloading(f"value:{char}", f"{char} review model", COACH_HF / char.lower(),
                            lambda: hf_hub_download(HF_REPO, f"coach/{char.lower()}/value.pt", local_dir=str(COACH_HF.parent)))
            except Exception as e:
                print(f"couldn't download the {char} value model: {e}", flush=True)


def policy_dir(char):
    """The policy folder for a character; downloaded from the Hugging Face model repo the first
    time it's needed when it isn't on this machine (Drill's own copy when there is one)."""
    d = ROOT / POLICY[char]
    if (d / "model.pt").is_file():
        return str(d)
    if char in _FETCHED:          # checked with Hugging Face once per run
        return _FETCHED[char]
    from huggingface_hub import snapshot_download
    if char in coach_manifest():
        sub = f"{char.lower()}/policy"
        downloading(f"policy:{char}", f"{char} model", COACH_HF / sub,
                    lambda: snapshot_download(HF_REPO, allow_patterns=[f"coach/{sub}/*"], local_dir=str(COACH_HF.parent)))
        out = str(COACH_HF / sub)
    else:
        name = HF_DIR.get(char, Path(POLICY[char]).name)
        downloading(f"policy:{char}", f"{char} model", HOME / "models" / name,
                    lambda: snapshot_download(HF_REPO, allow_patterns=[f"{name}/*"], local_dir=str(HOME / "models")))
        out = str(HOME / "models" / name)
    _FETCHED[char] = out
    return out


_FETCHED = {}


# models of specific players ({connect code: {char: policy dir}}, drill/player_models.json): an
# opponent with one is played by it instead of the generic model when Drill tries alternatives.
# Only models that predict that player's real inputs clearly better than the generic one go in
# (drill/player_model.py eval on held-out games).
_PLAYER_FILE = ROOT / "drill" / "player_models.json"
PLAYER_MODELS = json.loads(_PLAYER_FILE.read_text()) if _PLAYER_FILE.is_file() else {}


def own_model(player):
    """That player's own model for the character they're playing, or None."""
    d = PLAYER_MODELS.get(player.get("code") or "", {}).get(player["char"])
    return str(ROOT / d) if d and (ROOT / d / "model.pt").is_file() else None


def opp_policy(opp):
    """The policy that plays the opponent: their own model if there is one for this character."""
    return own_model(opp) or policy_dir(opp["char"])


# run-name character keys (tools/run.py CHARS), for finding a character's RL runs
RUN_CHAR = {"FOX": "fox", "FALCO": "falco", "MARTH": "marth", "SHEIK": "sheik", "ZELDA": "zelda",
            "CPTFALCON": "cptfalcon", "JIGGLYPUFF": "puff", "PEACH": "peach", "LUIGI": "luigi",
            "PIKACHU": "pikachu", "SAMUS": "samus", "YOSHI": "yoshi", "GANONDORF": "ganondorf", "DOC": "doc",
            "MARIO": "mario", "LINK": "link", "YLINK": "ylink", "ROY": "roy", "DK": "dk", "BOWSER": "bowser",
            "NESS": "ness", "MEWTWO": "mewtwo", "GAMEANDWATCH": "gameandwatch"}


def live_policy(char):
    """The bot for live play, on the CPU: the character's S RL model (fast enough for 60 fps:
    6.2 ms per frame on 4 threads, measured), else its usual policy (M: ~16 ms, the game then runs
    slower). Returns (dir, kind)."""
    key = RUN_CHAR.get(char)
    runs = ROOT / "runs"
    if key:
        # preference rises along the list: SF7u100 (Fox), then rl2 (100 updates), then rl-v4 (200, owner 2026-11-16)
        cands = [runs / "fox-S-bc1-s1.rl1-s0/policy/model.pt"] if key == "fox" else []
        for tag in ("rl2", "rl4"):
            cands += sorted(runs.glob(f"{key}-S-*.{tag}-s[0-9]/policy/model.pt"), key=lambda q: q.stat().st_mtime)
        cands = [c for c in cands if c.exists()]
        cands = [c for c in cands if (c.parent.parent / "run.json").exists()
                 and json.loads((c.parent.parent / "run.json").read_text()).get("status") in ("done", "legacy")]
        if cands:
            return str(cands[-1].parent), "S RL"
    return policy_dir(char), "default"


COLORS = ["#4cc9f0", "#f72585", "#b5e48c", "#ffb703", "#9d4edd", "#ff6b35", "#06d6a0", "#e0e0e0"]


# ── the Melee ISO: the one Slippi Launcher uses ─────────────────────────────────────────────────

def slippi_launcher_settings():
    for d in (Path.home() / ".config" / "Slippi Launcher",
              Path(os.environ.get("APPDATA", "")) / "Slippi Launcher",
              Path.home() / "Library" / "Application Support" / "Slippi Launcher"):
        f = d / "Settings"
        if f.is_file():
            try:
                d_ = json.loads(f.read_text())
                return d_.get("settings", d_)
            except Exception:
                pass
    return {}


class Iso:
    """The viewer's game files read straight out of the ISO (nothing is extracted or copied)."""

    def __init__(self, path):
        import struct
        self.path = str(path)
        with open(self.path, "rb") as f:
            h = f.read(0x440)
            if h[:6] != b"GALE01":
                raise ValueError("not an NTSC Melee disc")
            if h[7] != 2:
                raise ValueError(f"Melee version 1.0{h[7]}, Drill needs 1.02")
            dol, fst, fsz = struct.unpack(">III", h[0x420:0x42C])
            f.seek(fst)
            d = f.read(fsz)
            f.seek(dol)
            dh = f.read(0xE0)
        n = struct.unpack(">I", d[8:12])[0]
        strs = 12 * n
        self.files = {}
        for i in range(1, n):
            w, off, ln = struct.unpack(">III", d[12 * i:12 * i + 12])
            if w >> 24:
                continue
            name = d[strs + (w & 0xFFFFFF):].split(b"\0", 1)[0].decode()
            self.files[name] = (off, ln)
        end = max(struct.unpack(">I", dh[4 * k:4 * k + 4])[0] + struct.unpack(">I", dh[0x90 + 4 * k:0x94 + 4 * k])[0]
                  for k in range(18))
        self.files["main.dol"] = self.files["Start.dol"] = (dol, end)
        self.mtime = os.stat(self.path).st_mtime

    def read(self, name):
        off, ln = self.files[name]
        with open(self.path, "rb") as f:
            f.seek(off)
            return f.read(ln)


def find_iso(cfg):
    """(Iso or None, where it came from, path tried)."""
    tries = [(cfg.get("iso"), "your setting"), (slippi_launcher_settings().get("isoPath"), "Slippi Launcher"),
             (str(ROOT / "melee.iso"), "this folder")]
    last = None
    for p, src in tries:
        if p and Path(p).is_file():
            try:
                return Iso(p), src, p
            except Exception as e:
                last = (src, p, str(e))
    return None, last[0] if last else None, last[1] if last else None


def default_replay_dir():
    root = slippi_launcher_settings().get("rootSlpPath")
    if root and Path(root).is_dir():
        return str(root)
    for p in (Path.home() / "Slippi", Path.home() / "Documents" / "Slippi"):
        if p.is_dir():
            return str(p)
    return str(Path.home() / "Slippi")


def load_config():
    try:
        c = json.loads(CONFIG.read_text())
    except Exception:
        c = {}
    c.setdefault("replay_dir", default_replay_dir())
    c.setdefault("me", None)
    return c


def save_config(c):
    HOME.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(c, indent=1))


def norm_code(s):
    return (s or "").replace("＃", "#").strip() or None


def gid(path):
    return hashlib.sha1(str(path).encode()).hexdigest()[:16]


# ── library ──────────────────────────────────────────────────────────────────────────────────

class Library:
    def __init__(self):
        self.lock = threading.Lock()
        self.games, self.by_id, self.scanning, self.scanned_dir = [], {}, False, None
        self.cache_path = HOME / "library.json"
        try:
            self.cache = json.loads(self.cache_path.read_text())
        except Exception:
            self.cache = {}

    def header(self, path):
        from peppi_py import read_slippi
        from sim_play import EXT_TO_MELEE
        st = os.stat(path)
        key = f"{path}|{st.st_mtime_ns}|{st.st_size}"
        if key in self.cache:
            return self.cache[key]
        try:
            g = read_slippi(str(path), skip_frames=True)
        except Exception as e:
            h = dict(error=str(e)[:200])
        else:
            md = g.metadata or {}
            players = []
            for i, pl in enumerate(g.start.players):
                if not pl:
                    continue
                players.append(dict(port=i, char=EXT_TO_MELEE.get(pl.character), char_name=EXT_NAME.get(pl.character, "?"),
                                    code=norm_code(pl.netplay.code) if pl.netplay else None,
                                    name=pl.netplay.name if pl.netplay else None))
            place = {}
            if g.end and g.end.players:
                place = {int(p.port): p.placement for p in g.end.players}
            ver = tuple(g.start.slippi.version[:3])
            h = dict(start=md.get("startAt"), frames=md.get("lastFrame"), stage=STAGES.get(g.start.stage, f"stage {g.start.stage}"),
                     players=players, placement=place, version=".".join(map(str, ver)),
                     end=str(g.end.method.name) if g.end and g.end.method is not None else None)
        self.cache[key] = h
        return h

    def rescan(self, folder):
        """Scan `folder` in the background; `scanning` is set before this returns, so a status read
        right after it never shows the old folder's games as the new folder's."""
        with self.lock:
            if self.scanning:
                self.wanted = folder          # scanned as soon as this scan ends
                return
            self.scanning, self.wanted = True, None
        threading.Thread(target=self._scan, args=(folder,), daemon=True).start()

    def _scan(self, folder):
        try:
            files = sorted(Path(folder).rglob("*.slp"), key=lambda p: p.name, reverse=True)
            # practice packs (packs.py): games the bots played under the player's code, for practice
            # situations against characters the player has few games against
            packs = [p for p in (HOME / "packs").glob("*_vs_*/*.slp")] if (HOME / "packs").is_dir() else []
            games = []
            for p in files + packs:
                h = self.header(p)
                if "error" in h:
                    continue
                games.append(dict(id=gid(p), path=str(p), **(dict(pack=True) if p in packs else {}), **h))
            games.sort(key=lambda g: g.get("start") or "", reverse=True)
            with self.lock:
                self.games, self.by_id = games, {g["id"]: g for g in games}
                self.scanned_dir = folder
            HOME.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache))
        finally:
            with self.lock:
                nxt, self.wanted = getattr(self, "wanted", None), None
                self.scanning = nxt is not None
            if nxt is not None:
                self._scan(nxt)

    def codes(self):
        c = collections.Counter(p["code"] for g in self.games for p in g["players"] if p.get("code"))
        return c.most_common(12)


MIN_FRAMES = 600   # 10 s: a game that ended before anything happened (a quit at the start)


def support(game, me_code):
    """Why a game can't be analysed, or None."""
    pl = game["players"]
    if len(pl) != 2:
        return "Only 1v1 games can be analysed."
    mine = [p for p in pl if p.get("code") == me_code]
    if not mine:
        return "You aren't in this game."
    if (game.get("frames") or 0) < MIN_FRAMES:
        return "This game is too short to review."
    ver = tuple(int(x) for x in game["version"].split("."))
    if ver < (3, 18, 0):
        return "Recorded with an older Slippi version that the simulator can't reproduce exactly."
    for p in pl:
        if p["char"] in ("POPO", "NANA"):
            return "Ice Climbers aren't supported yet."
        if p["char"] not in POLICY:
            return f"No model for {p['char_name']} yet."
    return None


def summary(game, me_code, sim=False):
    """sim: also say whether the simulator here can replay the game (reads the whole file: for the
    game's own page, not the library list)."""
    pl = game["players"]
    me = next((p for p in pl if p.get("code") == me_code), None)
    opp = next((p for p in pl if p is not me), None) if me else None
    res = None
    if me and game.get("placement"):
        pm = game["placement"].get(str(me["port"]), game["placement"].get(me["port"]))
        if pm is not None:
            res = "win" if pm == 0 else "loss"
    return dict(id=game["id"], start=game.get("start"), frames=game.get("frames"), stage=game["stage"],
                me=me, opp=opp, result=res, players=pl, unsupported=support(game, me_code),
                reviewable=bool(me and value_path(me["char"])), pack=bool(game.get("pack")),
                opp_own_model=bool(opp and own_model(opp)),
                file=os.path.basename(game["path"]), **(dict(sim_note=sim_note(game["path"])) if sim else {}))


def sim_note(path=None):
    from seeds import sim_note as note
    return note(path)


# ── game analysis ────────────────────────────────────────────────────────────────────────────

_game_cache = {}


def point_at(points, frame):
    """The decision `frame` belongs to: the latest one at or before it, while the frame is still
    inside its stretch (the web app's nearestPoint; the stretches of neighbouring decisions overlap,
    so "the first that contains it" picked the previous decision most of the time)."""
    pt = None
    for p in points:
        if p["frame"] > frame:
            break
        pt = p
    return pt if pt is not None and frame < pt["frame"] + pt["wait"] + 30 else None


def analyse(game, me_code):
    """Decision points of the player and both players' percent/stocks per frame."""
    if game["id"] in _game_cache:
        return _game_cache[game["id"]]
    import decision_points as D
    from labels import describe
    me = next(p for p in game["players"] if p.get("code") == me_code)
    opp = next(p for p in game["players"] if p is not me)
    g, frames, st, f1, f4, hl, age, keep = D.load(game["path"], me["port"])
    ok, _ = D.can_act(st, f1, f4, hl, age)
    po_me = g.frames.ports[me["port"]].leader.post
    po_op = g.frames.ports[opp["port"]].leader.post
    x = np.asarray(po_me.position.x, np.float32)[keep]
    ox = np.asarray(po_op.position.x, np.float32)[keep]
    pct = np.asarray(po_me.percent, np.float32)[keep]
    opct = np.asarray(po_op.percent, np.float32)[keep]
    stk = np.asarray(po_me.stocks, np.int32)[keep]
    ostk = np.asarray(po_op.stocks, np.int32)[keep]
    pts = []
    for w in D.windows(frames, st, ok):
        if w["ended_by"] != "player" or w["frame"] < 0:
            continue
        i = w["idx"]
        pts.append(dict(frame=w["frame"], wait=w["length"], came=w["came_from"],
                        did=describe(me["char"], st[i:i + 60].tolist(), x[i:i + 60].tolist(), ox[i:i + 60].tolist()),
                        x=float(x[i]), ox=float(ox[i]), pct=float(pct[i]), opct=float(opct[i])))
    out = dict(id=game["id"], first=int(frames[0]), last=int(frames[-1]),
               me=me, opp=opp, points=pts,
               series=dict(frame0=int(frames[0]), me_pct=np.round(pct, 1).tolist(), opp_pct=np.round(opct, 1).tolist(),
                           me_stocks=stk.tolist(), opp_stocks=ostk.tolist()),
               _arrays=dict(frames=frames, st=st, x=x, ox=ox, pct=pct, opct=opct, stk=stk, ostk=ostk))
    _game_cache[game["id"]] = out
    return out


def real_outcome(an, frame, horizon):
    """What actually happened in the game over the same window: damage dealt/taken, stocks."""
    a = an["_arrays"]
    i = int(np.searchsorted(a["frames"], frame))
    j = min(len(a["frames"]) - 1, i + horizon)
    d = lambda v: float(np.clip(np.diff(v[i:j + 1]), 0, None).sum())
    s = lambda v: int(np.clip(-np.diff(v[i:j + 1]), 0, None).sum())
    from labels import describe
    did = describe(an["me"]["char"], a["st"][i:i + 60].tolist(), a["x"][i:i + 60].tolist(), a["ox"][i:i + 60].tolist())
    return dict(label=did, dealt=round(d(a["opct"]), 1), taken=round(d(a["pct"]), 1),
                stocks_taken=s(a["ostk"]), stocks_lost=s(a["stk"]))


# ── branch jobs ──────────────────────────────────────────────────────────────────────────────

# value models made before they recorded their policy: the BC policies they were trained on
LEGACY_V_POLICY = {"FALCO": "hf_eval/falco", "FOX": "runs/fox-M-bc2-mlr01-s1/policy"}


def load_value(char, device):
    """The character's value model, only if it was trained on the features of the policy the coach
    uses for that character now (a value model reads its policy's trunk; another trunk's features
    would give numbers that look fine and mean nothing). None otherwise."""
    from value import Value
    vp = value_path(char)
    if not vp:
        return None
    v = Value(str(vp), device)
    now = policy_dir(char)
    if v.policy_sha1:          # by content: the same policy on any machine
        if v.policy_sha1 == policy_sha1(now):
            return v
        made_on = f"{v.policy} (sha1 {v.policy_sha1[:10]})"
    else:
        made_on = v.policy or (str(ROOT / LEGACY_V_POLICY[char]) if char in LEGACY_V_POLICY else None)
    if not made_on or v.policy_sha1 or Path(made_on).resolve() != Path(now).resolve():
        print(f"value model for {char} was trained on {made_on}, the coach now uses {now}: not used "
              f"(retrain it: drill/value.py extract --char {char} --policy {now} ...)", flush=True)
        return None
    return v


def value_path(char):
    for p in (ROOT / "data" / "coach_rank" / f"value_{char.lower()}.pt", COACH_HF / char.lower() / "value.pt"):
        if p.is_file():
            return p
    return None


_SHA = {}


def policy_sha1(pdir):
    from value import file_sha1
    f = Path(pdir) / "model.pt"
    k = (str(f.resolve()), f.stat().st_mtime_ns)
    if k not in _SHA:
        _SHA[k] = file_sha1(f)
    return _SHA[k]


WATCH = 180   # frames a try runs after the decision, for watching (3 s)
PUNISH_CAP = 480   # frames a punish practice rep (or a master's try at one) runs at most (it ends by itself before)


def stretch_of(wait):
    """Frames a decision is judged over: from the moment you could act to 20 frames after you
    committed, at most 60 (as in drill/outcome_test.py)."""
    return int(min(60, wait + 20))


def reaction(char, st, x, ox):
    """The opponent's line from a branch, without the action they were already in at the branch
    frame (that isn't a reaction to your choice)."""
    from labels import describe
    k = next((i for i in range(1, len(st)) if st[i] != st[0]), 0)
    return describe(char, st[k:], x[k:], ox[k:]) if k else describe(char, st, x, ox)


class Cancelled(Exception):
    """The player moved on from the request this job answers."""


class Jobs:
    """One GPU worker thread: branch requests and game reviews, in order."""

    def __init__(self, device):
        self.device = device
        self.q = queue.PriorityQueue()   # (priority, order, ...): the player's own requests first
        self._n = 0
        self.jobs = {}
        self.brancher = None
        self.iso_path = None
        self.values = {}
        self.reviews = {}
        self.live_active = lambda: False   # set by App: someone is playing live (Try it yourself, practice)
        threading.Thread(target=self.loop, daemon=True).start()

    def submit(self, kind, game, an, **kw):
        jid = uuid.uuid4().hex[:12]
        self.jobs[jid] = dict(id=jid, kind=kind, state="queued", progress=0.0, game=game["id"], started=time.time(), **kw)
        self._n += 1
        # the player's own requests, then reviews, then grading practice situations (App._grade_loop)
        self.q.put((2 if kw.get("grade") else 1 if kw.get("review") else 0, self._n, jid, game, an))
        return self.jobs[jid]

    def cancel(self, jid):
        """Drop a request nobody is waiting for: a queued one never runs, a running one stops at its
        next simulated frame. Reviews, their master comparisons and the patterns report are kept (their
        results are saved and reused)."""
        job = self.jobs.get(jid)
        if not job or job["kind"] in ("review", "patterns") or job.get("review"):
            return False
        if job["state"] in ("done", "error", "cancelled"):
            return False
        job["cancel"] = True
        if job["state"] == "queued":
            job["state"] = "cancelled"
        return True

    def progress(self, job, scale=None):
        """The rollout's per-frame callback: records progress, and stops a cancelled job."""
        def cb(f):
            if job.get("cancel") or (job.get("grade") and self.urgent()):
                raise Cancelled()       # (grading gives way to anything the player asks for)
            job["progress"] = round(scale(f) if scale else f, 3)
            self.hold_for_live(job)
        return cb

    def hold_for_live(self, job):
        """Live play runs one frame every 16 ms on the CPU; a job's sims and models running beside it
        make frames late. Jobs wait while someone plays (they continue when the panel closes)."""
        while self.live_active() and not job.get("cancel"):
            time.sleep(0.05)

    def value(self, char):
        if self.values.get(char) is None:
            self.values[char] = load_value(char, self.device)
        return self.values[char]

    def loop(self):
        if str(self.device) == "cpu":
            import torch
            torch.set_num_threads(8)       # models on the processor: not every core (they'd starve live play)
        while True:
            self.run_job(*self.q.get()[2:])

    def urgent(self):
        """Is one of the player's own requests waiting (not a background review or its master tries)?"""
        with self.q.mutex:
            return bool(self.q.queue) and self.q.queue[0][0] == 0

    def yield_to_player(self):
        """Run the player's waiting requests now, from inside a long background job."""
        while self.urgent():
            try:
                item = self.q.get_nowait()
            except queue.Empty:
                return
            self.run_job(*item[2:])

    def run_job(self, jid, game, an):
        from branch import Brancher
        job = self.jobs[jid]
        try:
            if job.get("cancel"):
                raise Cancelled()
            job["state"] = "loading" if self.brancher is None else "running"
            if self.brancher is None:
                self.brancher = Brancher(self.device, iso=self.iso_path)
            job["state"] = "running"
            if job["kind"] == "review":
                self.do_review(job, game, an)
            elif job["kind"] == "lab":
                self.do_lab(jid, job, game, an)
            elif job["kind"] == "patterns":
                self.do_patterns(jid, job, game, an)
            elif job["kind"] == "earlier":
                self.do_earlier(jid, job, game, an)
            elif job["kind"] == "test":
                self.do_test(jid, job, game, an)
            else:
                self.do_branch(jid, job, game, an)
        except Cancelled:
            job["state"] = "cancelled"
            for d in (HOME / "branches").glob(f"{jid}*"):
                shutil.rmtree(d, ignore_errors=True)
        except Exception as e:
            traceback.print_exc()
            job.update(state="error", error=str(e)[:300])
            rv = self.reviews.get(game["id"]) if job.get("review") else None
            c = (rv or {}).get("compare", {}).get(str(job.get("frame")))
            if c is not None and c.get("job") == jid:   # a master comparison for the review: don't wait on it
                c.update(state="error")

    # reviews are kept on disk (a CPU review takes a minute or more, its master comparisons longer),
    # valid while the player, the value model and the policy are the ones they were made with
    def _review_key(self, an):
        char = an["me"]["char"]
        vp = value_path(char)
        # ver: bumped when what a review stores changes meaning (2: move labels skip a move already
        # under way; comparisons scored over the decision's own stretch)
        return dict(ver=2, me=an["me"].get("code"), value=str(vp), value_mtime=vp.stat().st_mtime if vp else None,
                    policy=str(Path(policy_dir(char)).resolve()),
                    opp_policy=str(Path(opp_policy(an["opp"])).resolve()))

    def have_review(self, game, an):
        if game["id"] in self.reviews:
            return True
        f = HOME / "reviews" / f"{game['id']}.json"
        try:
            rv = json.loads(f.read_text())
        except Exception:
            return False
        if rv.pop("key", None) != self._review_key(an):
            return False
        rv["compare"] = {fr: c for fr, c in (rv.get("compare") or {}).items() if c.get("state") == "done"}
        self.reviews[game["id"]] = rv
        return True

    def save_review(self, game, an):
        rv = self.reviews.get(game["id"])
        if rv is None:
            return
        d = HOME / "reviews"
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"{game['id']}.json.tmp"
        tmp.write_text(json.dumps(dict(rv, key=self._review_key(an))))
        tmp.replace(d / f"{game['id']}.json")

    def do_review(self, job, game, an, compare=True):
        """V along the game, and each decision's cost: what your choice did to the expected 5-second
        score, measured over its stretch (score during it + V after it - V before it)."""
        from value import game_value, score
        me = an["me"]
        V = self.value(me["char"])
        if V is None:
            raise RuntimeError(f"No review model for {me['char_name']} yet.")
        pdir = policy_dir(me["char"])
        m = self.brancher.model(pdir)[0]
        lock = self.brancher.lock
        def between(f):
            job["progress"] = round(0.95 * f, 3)
            self.hold_for_live(job)
            if self.urgent():   # the player asked for something: do it first (a CPU review takes minutes)
                lock.release()
                try:
                    self.yield_to_player()
                finally:
                    lock.acquire()
        with lock:
            frames, out = game_value(game["path"], me["port"], pdir, m, V, self.device, between=between)
        sc = score(out)
        a = an["_arrays"]
        fr_idx = {int(f): i for i, f in enumerate(a["frames"])}
        def v_at(f):
            i = int(np.clip(np.searchsorted(frames, f), 0, len(frames) - 1))
            return float(sc[i])
        def realized(f0, f1):
            i, j = fr_idx.get(f0), fr_idx.get(f1)
            if i is None or j is None:
                return None
            d = lambda v: float(np.clip(np.diff(v[i:j + 1]), 0, None).sum())
            st = lambda v: float(np.clip(-np.diff(v[i:j + 1]), 0, None).sum())
            return d(a["opct"]) - d(a["pct"]) + 40 * (st(a["ostk"]) - st(a["stk"]))
        pts = []
        for p in an["points"]:
            s_ = stretch_of(p["wait"])
            r = realized(p["frame"], p["frame"] + s_)
            if r is None or p["frame"] < frames[0]:
                continue
            pts.append(dict(frame=p["frame"], did=p["did"], stretch=s_,
                            cost=round(r + v_at(p["frame"] + s_) - v_at(p["frame"]), 2)))
        costs = np.array([p["cost"] for p in pts]) if pts else np.zeros(0)
        lo = np.sort(costs)[:12] if len(costs) else []
        hi = np.sort(costs)[-8:] if len(costs) else []
        for p in pts:
            p["tag"] = ("costly" if p["cost"] <= min(-8.0, lo[-1] if len(lo) else -8) else
                        "great" if p["cost"] >= max(8.0, hi[0] if len(hi) else 8) else None)
        step = max(1, len(frames) // 1500)
        # the comparisons are listed before the job says "done": the page stops polling at "done"
        cmp = {}
        for p in (pts if compare and not sim_note(game["path"]) else []):
            if p["tag"]:
                b = self.submit("branch", game, an, frame=p["frame"], k=16, horizon=-1, review=job["id"])
                cmp[str(p["frame"])] = dict(job=b["id"], state="queued")
        done = dict(state="done", progress=1.0, eval=[[int(f), round(float(v), 1)] for f, v in zip(frames[::step], sc[::step])],
                    points=pts, r2=float(V.r2) if V.r2 is not None else None, compare=cmp)
        self.reviews[game["id"]] = dict(job, **done, eval_full=[[int(f), float(v)] for f, v in zip(frames, sc)])
        job.update(done)
        self.save_review(game, an)

    def do_branch(self, jid, job, game, an):
        from labels import describe
        from value import score
        frame, k, horizon = job["frame"], job["k"], job["horizon"]
        me, opp = an["me"], an["opp"]
        out_dir = None if job.get("review") or job.get("grade") else HOME / "branches" / jid
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
        pol = {me["port"]: policy_dir(me["char"]), opp["port"]: opp_policy(opp)}
        V = self.value(me["char"])
        pt = point_at(an["points"], frame)
        s_ = 60 if job.get("defend") else stretch_of(pt["wait"] if pt else 40)
        if job.get("defend") and horizon == 0:
            horizon = job["horizon"] = PUNISH_CAP
        if horizon <= 0:         # auto: the decision (its stretch) and 2 s after it to watch;
            horizon = s_ + (WATCH if horizon == 0 else 1)   # -1: only what the score needs (review)
            job["horizon"] = horizon
        r = self.brancher.run(game["path"], frame, k, horizon, pol, out_dir=out_dir,
                              progress=self.progress(job),
                              value_at=(me["port"], [s_]) if V else None,
                              defend=(opp["port"], job["defend"]) if job.get("defend") else None)
        q = score(V(r["value_feats"][s_])) if V and s_ in r["value_feats"] else None
        options = []
        mp, op = me["port"], opp["port"]
        for i, ro in enumerate(r["rollouts"]):
            fr = ro["frames"]
            label = describe(me["char"], [f[mp][3] for f in fr], [f[mp][0] for f in fr], [f[op][0] for f in fr])
            oc = ro["outcome"]
            o = dict(i=i, label=label, group=label.split(" → ")[0],
                     color=COLORS[i % len(COLORS)], url=f"/api/branch/{jid}/{i}.slp",
                     opp_label=reaction(opp["char"], [f[op][3] for f in fr], [f[op][0] for f in fr], [f[mp][0] for f in fr]),
                     dealt=oc[op]["damage_taken"], taken=oc[mp]["damage_taken"],
                     stocks_taken=oc[op]["stocks_lost"], stocks_lost=oc[mp]["stocks_lost"])
            # (punish practice reads this) the frame, counted from the moment, the opponent was first hit on
            o["first_hit"] = next((n + 1 for n, (a_, b_) in enumerate(zip(fr, fr[1:])) if b_[op][5] > a_[op][5]), None)
            o["frames"] = len(fr)          # (tries have different lengths in punish practice)
            if ro.get("punish"):
                o["punish"] = ro["punish"]
            if q is not None and len(fr) > s_:
                seg = fr[:s_ + 1]
                d = lambda pp: float(np.clip(np.diff([f[pp][5] for f in seg]), 0, None).sum())
                st = lambda pp: float(np.clip(-np.diff([f[pp][6] for f in seg]), 0, None).sum())
                o["expected"] = round(d(op) - d(mp) + 40 * (st(op) - st(mp)) + float(q[i]), 1)
            options.append(o)
        you = real_outcome(an, frame, horizon)
        rv = self.reviews.get(game["id"])
        if q is not None and rv:
            # your expected score, judged the same way as the model's tries: what happened over the
            # stretch + V after it (V along your game, from the review)
            seg = real_outcome(an, frame, s_)
            you["expected"] = round(seg["dealt"] - seg["taken"] + 40 * (seg["stocks_taken"] - seg["stocks_lost"])
                                    + _v_near(rv["eval_full"], frame + s_), 1)
        job.update(state="done", progress=1.0, exact=r["exact"], seconds=r["seconds"], stretch=s_,
                   options=options, you=you, valued=q is not None)
        if job.get("review") and rv and "compare" in rv:
            c = rv["compare"].get(str(frame))
            if c is not None:
                exp = [o["expected"] for o in options if "expected" in o]
                by = collections.defaultdict(list)
                for o in options:
                    if "expected" in o:
                        by[o["group"]].append(o["expected"])
                many = {g_: float(np.mean(v)) for g_, v in by.items() if len(v) > 1}
                c.update(state="done", model=round(float(np.mean(exp)), 1) if exp else None,
                         you=you.get("expected"),
                         best=max(many, key=many.get) if many
                         else collections.Counter(o["group"] for o in options).most_common(1)[0][0])
                self.save_review(game, an)
        if out_dir:
            (out_dir / "result.json").write_text(json.dumps(job))


def _lab(self, jid, job, game, an):
    """The lab: put the fighters where the player set them after frame `at` of a real game (stage,
    characters and everything else come from that game), then the models play it out k ways.
    With `from_job`/`from_try`/`frame`: continue from that frame of an earlier lab try."""
    from labels import describe
    me, opp = an["me"], an["opp"]
    places = {int(p): tuple(map(float, v)) for p, v in job["place"].items()}
    at = int(job["at"])
    pads_slp, F = None, at + 1
    if job.get("from_job"):
        prev = self.jobs[job["from_job"]]
        pads_slp = prev["options"][int(job["from_try"])]["path"]
        F = max(at + 1, int(job["frame"]))
    out_dir = HOME / "branches" / jid
    pol = {me["port"]: policy_dir(me["char"]), opp["port"]: opp_policy(opp)}
    states = {int(p): st for p, st in (job.get("states") or {}).items()}
    r = self.brancher.run(game["path"], F, job["k"], job["horizon"], pol, out_dir=out_dir,
                          progress=self.progress(job),
                          place=(at, places, states), pads_slp=pads_slp)
    F = r["frame"]   # after the settle into the asked-for states
    mp, op = me["port"], opp["port"]
    options = []
    for i, ro in enumerate(r["rollouts"]):
        fr = ro["frames"]
        oc = ro["outcome"]
        options.append(dict(i=i, color=COLORS[i % len(COLORS)], url=f"/api/branch/{jid}/{i}.slp", path=ro["slp"],
                            label=describe(me["char"], [f[mp][3] for f in fr], [f[mp][0] for f in fr], [f[op][0] for f in fr]),
                            opp_label=describe(opp["char"], [f[op][3] for f in fr], [f[op][0] for f in fr], [f[mp][0] for f in fr]),
                            dealt=oc[op]["damage_taken"], taken=oc[mp]["damage_taken"],
                            stocks_taken=oc[op]["stocks_lost"], stocks_lost=oc[mp]["stocks_lost"]))
    job.update(state="done", progress=1.0, frame=F, exact=r["exact"], options=options, seconds=r["seconds"],
               unsettled=r.get("unsettled", []))


Jobs.do_lab = _lab

def _earlier(self, jid, job, game, an):
    """Could the spot at `frame` have been avoided? From up to 3 of your decisions in the 3 s before
    it, run the master and score every line at one common end point T (the end of this moment's
    stretch): what happened from that decision to T, plus V at T. Your line is scored the same way
    on the real game. Also counts how many master tries were in about the same spot at `frame`."""
    from labels import describe
    from value import score
    D = int(job["frame"])
    me, opp = an["me"], an["opp"]
    mp, op = me["port"], opp["port"]
    V = self.value(me["char"])
    if V is None:
        raise RuntimeError(f"No review model for {me['char_name']} yet.")
    if not self.have_review(game, an):
        self.do_review(dict(), game, an, compare=False)
    rv = self.reviews[game["id"]]
    pt = point_at(an["points"], D)
    T = min(D + stretch_of(pt["wait"] if pt else 40), an["last"])   # (a moment in the game's last second)
    # earlier decisions: the 3 latest that start 15+ frames before this one and within 3 s
    lo = D - 180
    cands = [p for p in an["points"] if lo <= p["frame"] <= D - 15 and (pt is None or p["frame"] < pt["frame"])]
    picks = []
    for p in reversed(cands):
        if not picks or picks[-1]["frame"] - p["frame"] >= 15:
            picks.append(p)
        if len(picks) == 3:
            break
    if not picks:
        raise RuntimeError("You didn't have another decision in the 3 seconds before this moment.")
    a = an["_arrays"]
    fi = {int(f): i for i, f in enumerate(a["frames"])}
    iD = fi.get(D)
    def realized_real(f0, f1):
        near = lambda f: fi.get(f, int(np.clip(np.searchsorted(a["frames"], f), 0, len(a["frames"]) - 1)))
        i, j = near(f0), near(f1)
        d = lambda v: float(np.clip(np.diff(v[i:j + 1]), 0, None).sum())
        st = lambda v: float(np.clip(-np.diff(v[i:j + 1]), 0, None).sum())
        return d(a["opct"]) - d(a["pct"]) + 40 * (st(a["ostk"]) - st(a["stk"]))
    v_T_real = _v_near(rv["eval_full"], T)
    pol = {mp: policy_dir(me["char"]), op: opp_policy(opp)}
    rows = []
    for n, p in enumerate(picks):
        E = int(p["frame"])
        steps = T - E
        sub = f"{jid}_{n}"
        out_dir = HOME / "branches" / sub
        out_dir.mkdir(parents=True, exist_ok=True)
        r = self.brancher.run(game["path"], E, job["k"], steps + 1, pol, out_dir=out_dir,
                              progress=self.progress(job, lambda f, n=n: (n + f) / len(picks)),
                              value_at=(mp, [steps]))
        if steps not in r["value_feats"]:
            continue
        q = score(V(r["value_feats"][steps]))
        tries = []
        for i, ro in enumerate(r["rollouts"]):
            fr = ro["frames"]
            if len(fr) <= steps:
                continue
            seg = fr[:steps + 1]
            d = lambda pp: float(np.clip(np.diff([f[pp][5] for f in seg]), 0, None).sum())
            st = lambda pp: float(np.clip(-np.diff([f[pp][6] for f in seg]), 0, None).sum())
            k = D - E                                  # this try at the moment you were looking at
            same = None
            if iD is not None and len(fr) > k:
                f = fr[k]
                same = bool(abs(f[mp][0] - a["x"][iD]) < 15 and abs(f[op][0] - a["ox"][iD]) < 15
                            and abs(f[mp][5] - a["pct"][iD]) < 5)
            tries.append(dict(i=i, color=COLORS[i % len(COLORS)], url=f"/api/branch/{sub}/{i}.slp",
                              label=describe(me["char"], [f[mp][3] for f in fr], [f[mp][0] for f in fr], [f[op][0] for f in fr]),
                              opp_label=reaction(opp["char"], [f[op][3] for f in fr], [f[op][0] for f in fr], [f[mp][0] for f in fr]),
                              expected=round(d(op) - d(mp) + 40 * (st(op) - st(mp)) + float(q[i]), 1), same=same))
        if not tries:
            continue
        you = round(realized_real(E, T) + v_T_real, 1)
        ex = np.array([t["expected"] for t in tries])
        rows.append(dict(frame=E, did=p["did"], you=you, master=round(float(ex.mean()), 1),
                         se=round(float(ex.std(ddof=1) / np.sqrt(len(ex))) if len(ex) > 1 else 0.0, 1),
                         same=sum(1 for t in tries if t["same"]), n=len(tries), exact=r["exact"], tries=tries))
    if not rows:
        raise RuntimeError("The simulator couldn't play out the earlier moments in this game.")
    job.update(state="done", progress=1.0, frame=D, end=T, rows=rows)


Jobs.do_earlier = _earlier


def _test(self, jid, job, game, an):
    """Test one option against many opponent responses: from the branch frame, your side presses
    exactly what the chosen try (or you, in the real game) pressed until that first move is under
    way (its first action change + 8 frames, at most the decision's stretch); the master takes over
    from there, and the opponent is sampled fresh in every try. Each try is scored like the others
    (what happened over the stretch + V after it); the spread is the opponent's choices and DI."""
    from labels import describe
    from value import score
    from peppi_py import read_slippi
    F = int(job["frame"])
    me, opp = an["me"], an["opp"]
    mp, op = me["port"], opp["port"]
    V = self.value(me["char"])
    if V is None:
        raise RuntimeError(f"No review model for {me['char_name']} yet.")
    pt = point_at(an["points"], F)
    s_ = stretch_of(pt["wait"] if pt else 40)
    if job.get("source") == "you":
        src = game["path"]
        a = an["_arrays"]
        i0 = int(np.searchsorted(a["frames"], F))
        st, x, ox = (a[k][i0:i0 + 61].tolist() for k in ("st", "x", "ox"))
    else:
        src = next((HOME / "branches" / str(job["from_job"])).glob(f"branch_*_{int(job['from_try'])}.slp"), None)
        if src is None:
            raise RuntimeError("That try is gone; ask what a master would do again.")
        g = read_slippi(str(src))
        keep = np.asarray(g.frames.id) >= F
        pm, po = g.frames.ports[mp].leader.post, g.frames.ports[op].leader.post
        st = np.asarray(pm.state)[keep][:61].tolist()
        x, ox = (np.asarray(v_.position.x)[keep][:61].tolist() for v_ in (pm, po))
    # press exactly what the source pressed until its first move (as the label names it) is under
    # way: 10 frames into it, enough for a jump squat before a wavedash's air dodge. No move: the stretch.
    move, starts = describe(me["char"], st, x, ox, with_starts=True)
    n = min(60, starts[0] + 10) if starts else s_
    out_dir = HOME / "branches" / jid
    out_dir.mkdir(parents=True, exist_ok=True)
    pol = {mp: policy_dir(me["char"]), op: opp_policy(opp)}
    horizon = s_ + WATCH
    r = self.brancher.run(game["path"], F, job["k"], horizon, pol, out_dir=out_dir,
                          progress=self.progress(job),
                          value_at=(mp, [s_]), force=(mp, str(src), n))
    q = score(V(r["value_feats"][s_]))
    tries = []
    for i, ro in enumerate(r["rollouts"]):
        fr = ro["frames"]
        if len(fr) <= s_:
            continue
        seg = fr[:s_ + 1]
        d = lambda pp: float(np.clip(np.diff([f[pp][5] for f in seg]), 0, None).sum())
        sk = lambda pp: float(np.clip(-np.diff([f[pp][6] for f in seg]), 0, None).sum())
        opp_label = reaction(opp["char"], [f[op][3] for f in fr], [f[op][0] for f in fr], [f[mp][0] for f in fr])
        tries.append(dict(i=i, url=f"/api/branch/{jid}/{i}.slp",
                          label=describe(me["char"], [f[mp][3] for f in fr], [f[mp][0] for f in fr], [f[op][0] for f in fr]),
                          opp_label=opp_label, opp_first=opp_label.split(" → ")[0],
                          expected=round(d(op) - d(mp) + 40 * (sk(op) - sk(mp)) + float(q[i]), 1)))
    if len(tries) < 2:
        raise RuntimeError("The simulator couldn't play this option out here.")
    ex = np.array([t["expected"] for t in tries])
    by = collections.defaultdict(list)
    for t in tries:
        by[t["opp_first"]].append(t["expected"])
    responses = sorted(([k_, len(v), round(float(np.mean(v)), 1)] for k_, v in by.items()), key=lambda x: -x[1])
    first = move.split(" → ")[0]
    job.update(state="done", progress=1.0, frame=F, stretch=s_, forced=n, move=first,
               same=sum(1 for t in tries if t["label"].split(" → ")[0] == first), horizon=horizon, exact=r["exact"],
               mean=round(float(ex.mean()), 1), se=round(float(ex.std(ddof=1) / np.sqrt(len(ex))), 1),
               sd=round(float(ex.std(ddof=1)), 1), p10=round(float(np.percentile(ex, 10)), 1),
               p50=round(float(np.percentile(ex, 50)), 1), p90=round(float(np.percentile(ex, 90)), 1),
               responses=responses, tries=tries)


Jobs.do_test = _test


def game_state(game, me_code, frame):
    """Both players' position, facing and percent at a frame of a game (the lab's starting point)."""
    from peppi_py import read_slippi
    g = read_slippi(game["path"])
    ids = np.asarray(g.frames.id)
    same = np.flatnonzero(ids == frame)      # rollback repeats ids: the last copy is what happened
    i = int(same[-1]) if len(same) else int(np.clip(np.searchsorted(ids, frame), 0, len(ids) - 1))
    out = []
    for p in game["players"]:
        po = g.frames.ports[p["port"]].leader.post
        out.append(dict(port=p["port"], char=p["char"], char_name=p["char_name"], me=p.get("code") == me_code,
                        x=float(np.asarray(po.position.x)[i]), y=float(np.asarray(po.position.y)[i]),
                        facing=1 if float(np.asarray(po.direction)[i]) > 0 else -1,
                        percent=float(np.asarray(po.percent)[i])))
    return dict(frame=int(ids[i]), stage=game["stage"], players=out)


EDGE = {"Battlefield": 68.4, "Dream Land": 77.27, "Final Destination": 85.57, "Yoshi's Story": 56.0,
        "Fountain of Dreams": 63.35, "Pokémon Stadium": 87.75}


def situation(p, stage):
    """A decision's situation in plain words: what you just came out of, where, how far away."""
    c = (p.get("came") or "")
    if c.startswith(("DAMAGE", "TUMBLING", "DOWN_", "LYING", "TECH", "NEUTRAL_TECH", "FORWARD_TECH", "BACKWARD_TECH",
                     "GROUND_GETUP", "THROWN")):
        what = "after getting hit"
    elif c.startswith(("SHIELD", "GUARD")):
        what = "out of shield"
    elif "LANDING" in c:
        what = "after landing"
    elif c.startswith(("EDGE", "CLIFF")):
        what = "on the ledge"
    elif c.startswith(("NAIR", "FAIR", "BAIR", "UAIR", "DAIR", "FTILT", "UPTILT", "DOWNTILT", "FSMASH", "UPSMASH",
                       "DOWNSMASH", "NEUTRAL_ATTACK", "DASH_ATTACK", "GRAB", "THROW")) or c.isdigit():
        what = "after your attack"
    elif c.startswith(("DASHING", "RUNNING", "TURNING", "WALK", "RUN_BRAKE")):
        what = "while moving"
    elif c.startswith(("JUMPING", "FALLING", "KNEE_BEND", "AIRDODGE")):
        what = "in the air"
    else:
        what = "standing"
    edge = EDGE.get(stage, 70.0)
    if abs(p["x"]) > edge + 2:
        where = "off stage"
    else:
        d = abs(p["x"] - p["ox"])
        where = "close" if d < 20 else "mid range" if d < 55 else "far apart"
    return f"{what} · {where}"


def _patterns(self, jid, job, games, me_code):
    """Across many games: review each, group decisions by situation, find the situations that
    cost you most consistently, and run master tries at example moments of each."""
    import random as _r
    pkey = _patterns_key(games, me_code)
    pfile = HOME / "patterns" / (hashlib.sha1(json.dumps(pkey, sort_keys=True).encode()).hexdigest()[:16] + ".json")
    try:
        saved = json.loads(pfile.read_text())
        if saved.pop("key") == pkey:
            job.update(state="done", progress=1.0, **saved)
            return
    except Exception:
        pass
    rows = []
    for gi, g in enumerate(games):
        job.update(progress=round(0.7 * gi / len(games), 3), message=f"Reviewing game {gi + 1} of {len(games)}…")
        try:
            an = analyse(g, me_code)
            if not self.have_review(g, an):
                rj = dict(id=uuid.uuid4().hex[:12], kind="review", state="running")
                self.do_review(rj, g, an, compare=False)
            rv = self.reviews[g["id"]]
        except Exception as e:
            traceback.print_exc()
            continue
        by_f = {p["frame"]: p for p in an["points"]}
        for p in rv["points"]:
            q = by_f.get(p["frame"])
            if q:
                rows.append(dict(game=g["id"], frame=p["frame"], cost=p["cost"], did=p["did"],
                                 sit=situation(q, g["stage"]), first=p["did"].split(" → ")[0]))
    if not rows:
        raise RuntimeError("No reviewable games found.")
    costs = np.array([r["cost"] for r in rows])
    base = float(costs.mean())
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["sit"]].append(r)
    found = []
    for sit, rs in groups.items():
        c = np.array([r["cost"] for r in rs])
        if len(rs) < 12:
            continue
        se = float(c.std(ddof=1) / np.sqrt(len(c)))
        found.append(dict(situation=sit, n=len(rs), mean=round(float(c.mean()) - base, 2), se=round(se, 2),
                          t=(float(c.mean()) - base) / max(se, 1e-6), rows=rs))
    found.sort(key=lambda f: f["t"])
    worst = [f for f in found if f["t"] < -2][:6] or found[:3]
    rng = _r.Random(0)
    for wi, f in enumerate(worst):
        yours = collections.Counter(r["first"] for r in f["rows"])
        f["you"] = [[k, round(v / f["n"], 2)] for k, v in yours.most_common(4)]
        ex = sorted(f["rows"], key=lambda r: r["cost"])[:3] + rng.sample(f["rows"], min(3, len(f["rows"])))
        seen, examples = set(), []
        for r in ex:
            if (r["game"], r["frame"]) not in seen:
                seen.add((r["game"], r["frame"]))
                examples.append(r)
        master = collections.Counter()
        tot = 0
        for ei, r in enumerate(examples[:5]):
            job.update(progress=round(0.7 + 0.3 * (wi + ei / 5) / len(worst), 3),
                       message=f"Asking the master about \"{f['situation']}\" ({ei + 1}/5)…")
            g = next(x for x in games if x["id"] == r["game"])
            an = analyse(g, me_code)
            sub = dict(id=uuid.uuid4().hex[:12], kind="branch", state="running", frame=r["frame"], k=8, horizon=120)
            try:
                self.do_branch(sub["id"], sub, g, an)
            except Exception:
                continue
            for o in sub["options"]:
                master[o["label"].split(" → ")[0]] += 1
                tot += 1
        f["master"] = [[k, round(v / tot, 2)] for k, v in master.most_common(4)] if tot else []
        start_of = {x["id"]: x.get("start") for x in games}
        f["examples"] = [dict(game=r["game"], frame=r["frame"], did=r["did"], cost=r["cost"], start=start_of.get(r["game"]))
                         for r in examples[:6]]
        del f["rows"]
    res = dict(patterns=worst, decisions=len(rows), games=len(games), base=round(base, 2))
    pfile.parent.mkdir(parents=True, exist_ok=True)
    tmp = pfile.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(res, key=pkey)))
    tmp.replace(pfile)
    job.update(state="done", progress=1.0, **res)


def _patterns_key(games, me_code):
    """A saved patterns result is valid while the games, the player, the value model and the
    policies (both sides' masters) are the same."""
    char = next(pl["char"] for pl in games[0]["players"] if pl.get("code") == me_code)
    vp = value_path(char)
    return dict(me=me_code, char=char, games=[g["id"] for g in games], value=str(vp),
                value_mtime=vp.stat().st_mtime if vp else None, policies={k: str(v) for k, v in sorted(POLICY.items())})


Jobs.do_patterns = _patterns


def _v_near(ev, f):
    fs = np.array([e[0] for e in ev])
    return float(ev[int(np.clip(np.searchsorted(fs, f), 0, len(ev) - 1))][1])


# ── HTTP ─────────────────────────────────────────────────────────────────────────────────────

class App:
    def __init__(self, device):
        self.cfg = load_config()
        self.lib = Library()
        self.jobs = Jobs(device)
        self.pattern_cache = {}
        self.iso, self.iso_from, self.iso_path = find_iso(self.cfg)
        self.live, self.cpu, self.cpu_values = {}, None, {}   # live play: sessions, CPU models
        self.attempts = {}                                    # finished attempts' .slp, by session id
        # (a prepared attempt nobody starts stops holding the jobs after two minutes: a closed or
        # crashed tab can leave one behind)
        self.jobs.live_active = lambda: any(
            s.state in ("preparing", "live") or (s.state == "ready" and time.time() - getattr(s, "ready_at", 0) < 120)
            for s in list(self.live.values()))
        self.scripted_player = False                          # --scripted-player (tests)
        import practice
        self.train = practice.Index(HOME)                        # punish practice: situations in every game, reps done
        self.live_slot = 0
        threading.Thread(target=self._index_loop, daemon=True).start()
        threading.Thread(target=self._grade_loop, daemon=True).start()
        self.device_note = None                               # why the models are on the processor, if they are
        self.jobs.iso_path = self.iso_path if self.iso else None
        self.lib.rescan(self.cfg["replay_dir"])
        threading.Thread(target=sync_coach_values, daemon=True).start()

    def _index_loop(self):
        """Keep the practice index in step with the library: (re)index after every scan."""
        seen = None
        while True:
            time.sleep(1.0)
            try:
                if self.lib.scanning or not self.lib.games:
                    continue
                me = self.me()
                self._scan_packs()
                key = (self.lib.scanned_dir, len(self.lib.games), me)
                if key == seen or me is None:
                    continue
                paths = [g["path"] for g in self.lib.games
                         if len(g["players"]) == 2 and any(pl.get("code") == me for pl in g["players"])]
                self.train.build(paths, me, jobs=4, packs=[g["path"] for g in self.lib.games if g.get("pack")])
                seen = key
            except Exception:
                traceback.print_exc()

    def _grade_loop(self):
        """Have the master try the practice situations the player didn't punish, one at a time while
        nothing else is going on, and keep how often it punishes each (practice.Index.set_grade): the
        decks then lead with the real drops. Only with the models on the GPU, never beside live play
        or the player's requests, and up to practice.GRADE_CAP situations per kind."""
        import practice
        import statistics
        if str(self.jobs.device) != "cuda" or self.cfg.get("grade") is False or os.environ.get("DRILL_GRADE") == "0":
            return
        ids, n_games = {}, None
        while True:
            time.sleep(0.3)
            try:
                st = self.train.stats()
                if not st["ready"] or self.jobs.live_active() or not self.jobs.q.empty() or self.lib.scanning:
                    time.sleep(1.0)
                    continue
                if n_games != len(self.lib.games):
                    ids, n_games = {g["path"]: g for g in self.lib.games}, len(self.lib.games)
                me = self.me()
                nxt = self.train.next_ungraded(lambda path: path in ids and not support(ids[path], me) and not sim_note(path))
                if nxt is None:
                    time.sleep(20.0)
                    continue
                row, it = nxt
                g = ids[row["path"]]
                try:
                    an = analyse(g, me)
                    defend, frame = self.spec(g, an, dict(start=it["start"], air=practice.KINDS[it["kind"]]["air"]))
                except Exception as e:
                    self.train.set_grade(row["path"], it["start"], dict(error=str(e)[:120]))
                    continue
                job = self.jobs.submit("branch", g, an, frame=max(0, min(frame, an["last"] - 2)), k=8, horizon=0,
                                       defend=defend, grade=True)
                while job["state"] not in ("done", "error", "cancelled"):
                    time.sleep(0.05)
                self.jobs.jobs.pop(job["id"], None)
                if job["state"] == "error":
                    self.train.set_grade(row["path"], it["start"], dict(error=str(job.get("error"))[:120]))
                elif job["state"] == "done":
                    ps = [(o["punish"], practice.punish_path(o["label"])) for o in job["options"] if o.get("punish")]
                    good = [(p_, grp) for p_, grp in ps if p_["verdict"] == "punished"]
                    label = collections.Counter(grp for _, grp in good).most_common(1)[0][0] if good else None
                    self.train.set_grade(row["path"], it["start"], dict(
                        p=len(good), n=len(ps), hit=sum(p_["hits"] > 0 for p_, _ in ps),
                        dmg=round(statistics.mean(p_["damage"] for p_, _ in ps), 1),
                        hits=round(statistics.mean(p_["hits"] for p_, _ in ps), 1), kills=sum(p_["kill"] for p_, _ in ps),
                        first=int(statistics.median(p_["hit_after"] for p_, _ in good)) if good else None, label=label))
            except Exception:
                traceback.print_exc()
                time.sleep(5.0)

    def _scan_packs(self):
        """New practice-pack games (packs.py may be making them right now) join the library."""
        d = HOME / "packs"
        n = len(list(d.glob("*_vs_*/*.slp"))) if d.is_dir() else 0
        if n != getattr(self, "_n_packs", None) and not self.lib.scanning:
            if getattr(self, "_n_packs", None) is not None or n != sum(1 for g in self.lib.games if g.get("pack")):
                self.lib.rescan(self.cfg["replay_dir"])
            self._n_packs = n

    def spec(self, g, an, d):
        """punish.spec for a request's `defend` (raises ValueError with a sentence)."""
        import punish
        opp = next((r["opp"] for r in [self.train.rows.get(g["path"]) or {}] if r.get("opp")), None)
        return punish.spec(g, an["me"]["port"], an["opp"]["port"], int(d["start"]), d.get("di") or "recorded",
                           d.get("tech") or "mix", d.get("getup") or "mix", d.get("air"),
                           weights=self.train.weights(opp) if opp and "real" in (d.get("tech"), d.get("getup")) else None)

    def cpu_models(self):
        """Models on the CPU for live play (the GPU may be training)."""
        if self.cpu is None:
            import torch
            from branch import Brancher
            torch.set_num_threads(4)
            self.cpu = Brancher("cpu", iso=self.iso_path if self.iso else None)
        return self.cpu

    def cpu_value(self, char):
        if self.cpu_values.get(char) is None:
            self.cpu_values[char] = load_value(char, "cpu")
        return self.cpu_values[char]

    def start_live(self, g, an, frame, speed=1.0, lab=None, lead=60, script=None, defend=None, keep=None):
        """lead: frames of the real game before the moment (practice reps after the first use less).
        script: {port: slp} that side presses these recorded inputs (tests, --scripted-player).
        defend: punish practice, the opponent's options (punish.spec).
        keep: a session id that goes on (the rep being played) while this one gets ready."""
        from live import LiveSession
        kept = self.live.get(keep) if keep else None
        if kept is not None and kept.state not in ("preparing", "ready", "live"):
            kept = None
        for old in list(self.live.values()):          # one at a time (and the one kept)
            if old is kept:
                continue
            old.stop()
            th = getattr(old, "thread", None)          # (both use the same CPU models' frame windows)
            if th is not None:
                th.join(timeout=10)
            if (old.result or {}).get("slp"):          # a finished attempt stays downloadable
                self.attempts[old.id] = old.result["slp"]
        while len(self.attempts) > 50:
            self.attempts.pop(next(iter(self.attempts)))
        self.live.clear()
        if kept is not None:
            self.live[kept.id] = kept
        self.live_slot = 1 - kept.slot if kept is not None else 0
        me, opp = an["me"], an["opp"]
        pt = point_at(an["points"], frame)
        bot, kind = live_policy(opp["char"])
        sid = uuid.uuid4().hex[:12]
        sess = LiveSession(self.cpu_models(), g["path"], (me["port"], me["char"]), (opp["port"], opp["char"]),
                           frame, 60 if defend else stretch_of(pt["wait"] if pt and not lab else 40), bot, policy_dir(me["char"]),
                           self.cpu_value(me["char"]), iso=self.iso_path if self.iso else None, lead=lead,
                           after=PUNISH_CAP - 60 if defend else WATCH,
                           out_dir=HOME / "live" / sid, script=script, defend=defend, slot=self.live_slot,
                           max_speed=getattr(kept, "max_speed", None) if kept is not None else None,
                           place=(int(lab["at"]), {int(q): tuple(map(float, x)) for q, x in lab["place"].items()},
                                  lab.get("states") or {}) if lab else None)
        sess.id, sess.bot_kind, sess.game = sid, kind, g["id"]
        self.live[sid] = sess

        def work():
            import torch
            torch.set_num_threads(4)    # per thread: the bot's forward on 4 cores (more only adds contention)
            try:
                sess.prepare()
                sess.run()
            except Exception:
                traceback.print_exc()
            pun = (sess.result or {}).get("punish")
            if pun and defend:                  # the practice log (the Train page's "your practice")
                self.train.log(dict(game=g["id"], start=defend["start"], kind=defend["kind"], move=defend["move"],
                                    opp=opp["char"], di=defend["di"], tech=defend["tech"], getup=defend["getup"],
                                    verdict=pun["verdict"], damage=pun["damage"], hits=pun["hits"], kill=pun["kill"],
                                    their=[e["choice"] for e in pun["their"] if e["what"] != "di"]))
        sess.thread = threading.Thread(target=work, daemon=True)
        sess.thread.start()
        return sess

    def me(self):
        if self.cfg.get("me"):
            return self.cfg["me"]
        codes = self.lib.codes()
        return codes[0][0] if codes else None


def only_player(data, port):
    """A copy of a .slp with every player but `port` (0-based) removed: their frame events and
    their items are dropped and their Game Start slot is marked empty. Used to draw ghosts of
    the player being coached only."""
    import struct
    i0 = data.find(b"raw[$U#l") + 8
    n = struct.unpack_from(">I", data, i0)[0]
    raw, tail = data[i0 + 4:i0 + 4 + n], data[i0 + 4 + n:]
    assert raw[0] == 0x35
    sizes = {raw[2 + 3 * k]: struct.unpack_from(">H", raw, 3 + 3 * k)[0] for k in range((raw[1] - 1) // 3)}
    sizes[0x35] = raw[1]
    out, i = bytearray(), 0
    while i < len(raw):
        c = raw[i]
        if c not in sizes:
            raise ValueError(f"unknown event 0x{c:02x}")
        ev = raw[i:i + 1 + sizes[c]]
        i += 1 + sizes[c]
        if c in (0x37, 0x38) and ev[5] != port:          # pre-/post-frame: player index at 5
            continue
        if c == 0x3B and len(ev) > 0x2A and ev[0x2A] not in (port, 0xFF):   # item: owner at 0x2A
            continue
        if c == 0x36:                                    # game start: 4 player blocks of 0x24 at 0x65
            ev = bytearray(ev)
            for q in range(4):
                if q != port:
                    ev[0x65 + 0x24 * q + 1] = 3          # player type 3 = empty
            ev = bytes(ev)
        out += ev
    return data[:i0] + struct.pack(">I", len(out)) + bytes(out) + tail


class Handler(BaseHTTPRequestHandler):
    app: App = None

    def log_message(self, fmt, *args):
        pass

    def send_json(self, obj, code=200):
        b = json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def send_file(self, path, ctype=None):
        path = Path(path)
        if not path.is_file():
            return self.send_json(dict(error="not found"), 404)
        b = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype or mimetypes.guess_type(str(path))[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def send_bytes(self, b, ctype="application/octet-stream"):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def stream_live(self, sess):
        """Server-sent events: "f" = one frame's Slippi events (base64), "s" = the session's status."""
        import base64
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        q = sess.listen()
        try:
            while True:
                try:
                    kind, data = q.get(timeout=15)
                except queue.Empty:
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                    continue
                if kind == "f":
                    msg = b"event: f\ndata: " + base64.b64encode(data) + b"\n\n"
                else:
                    msg = b"event: s\ndata: " + json.dumps(dict(data, id=sess.id, bot_kind=sess.bot_kind)).encode() + b"\n\n"
                self.wfile.write(msg)
                self.wfile.flush()
                if kind == "s" and data.get("state") in ("done", "error", "stopped"):
                    break
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            if q in sess.listeners:
                sess.listeners.remove(q)

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        try:
            self.route_get()
        except BrokenPipeError:
            pass
        except Exception as e:
            traceback.print_exc()
            self.send_json(dict(error=str(e)[:300]), 500)

    def do_HEAD(self):
        if self.path.startswith("/gamefiles/"):
            return self.do_GET()
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        try:
            self.route_post()
        except (KeyError, ValueError, TypeError) as e:    # a field missing from the request, or not a number
            traceback.print_exc()
            self.send_json(dict(error=f"Bad request ({type(e).__name__}: {str(e)[:200]})."), 400)
        except Exception as e:
            traceback.print_exc()
            self.send_json(dict(error=str(e)[:300]), 500)

    def route_get(self):
        a = self.app
        u = urlparse(self.path)
        p = u.path
        if p == "/api/status":
            import torch
            return self.send_json(dict(replay_dir=a.cfg["replay_dir"], replay_dir_exists=Path(a.cfg["replay_dir"]).is_dir(),
                                       me=a.me(), codes=a.lib.codes(), games=sum(1 for g in a.lib.games if not g.get("pack")),
                                       scanning=a.lib.scanning,
                                       gpu=torch.cuda.is_available() and a.jobs.device != "cpu",
                                       device=a.jobs.device, device_note=a.device_note,
                                       sim=dict(ok=sim_note() is None, note=sim_note() or old_sim_note()),
                                       iso=dict(ok=a.iso is not None, source=a.iso_from, path=a.iso_path)))
        if p == "/api/models":
            # what's on this machine and what's downloading (a policy downloads the first time it's needed)
            def have_policy(char):
                name = HF_DIR.get(char, Path(POLICY[char]).name)
                return any((d / "model.pt").is_file() for d in (ROOT / POLICY[char], COACH_HF / char.lower() / "policy",
                                                                 HOME / "models" / name))
            chars = {c: dict(policy=have_policy(c), review=value_path(c) is not None) for c in POLICY}
            dl = {k: dict(v, bytes=folder_bytes(v["folder"])) for k, v in list(DOWNLOADS.items())}
            return self.send_json(dict(chars=chars, downloads=dl,
                                       downloading=any(v["state"] == "downloading" for v in dl.values())))
        m = re.fullmatch(r"/api/live/(\w+)(/prefix\.slp|/stream|/attempt\.slp)?", p)
        if m:
            sess = a.live.get(m.group(1))
            if sess is None and m.group(2) == "/attempt.slp" and m.group(1) in a.attempts:
                return self.send_file(a.attempts[m.group(1)], "application/octet-stream")
            if sess is None:
                return self.send_json(dict(error="That attempt is over; start again."), 404)
            what = m.group(2)
            if what is None:
                return self.send_json(dict(sess.status(), id=sess.id, bot_kind=sess.bot_kind))
            if what == "/prefix.slp":
                if sess.prefix is None:
                    return self.send_json(dict(error="not ready"), 409)
                return self.send_bytes(sess.prefix)
            if what == "/attempt.slp":
                return self.send_file((sess.result or {}).get("slp") or "/nonexistent", "application/octet-stream")
            return self.stream_live(sess)
        if p == "/api/games":
            if parse_qs(urlparse(self.path).query).get("scan") != ["0"]:
                a.lib.rescan(a.cfg["replay_dir"])     # picks up games played since the last look
            me = a.me()
            return self.send_json(dict(me=me, scanning=a.lib.scanning,
                                       games=[summary(g, me) for g in a.lib.games
                                              if any(pl.get("code") == me for pl in g["players"]) and not g.get("pack")]))
        m = re.fullmatch(r"/api/game/(\w+)(/replay\.slp)?", p)
        if m:
            g = a.lib.by_id.get(m.group(1))
            if not g:
                return self.send_json(dict(error="That game isn't in your replay folder (it may have been moved or deleted)."), 404)
            if m.group(2):
                return self.send_file(g["path"], "application/octet-stream")
            s = summary(g, a.me(), sim=True)
            if s["unsupported"]:
                return self.send_json(dict(summary=s))
            an = analyse(g, a.me())
            return self.send_json(dict(summary=s, **{k: v for k, v in an.items() if not k.startswith("_")}))
        if p == "/api/train":
            return self.send_json(a.train.stats())
        if p == "/api/train/deck":
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            me = a.me()
            ids = {g["path"]: g for g in a.lib.games}
            old_sim = bool(old_sim_note())

            def usable(path):
                g = ids.get(path)
                if g is None or support(g, me):
                    return False
                return not (old_sim and tuple(int(x) for x in g["version"].split(".")) >= (3, 20, 0))
            try:
                n, seed = max(1, min(200, int(q.get("n", 30)))), (int(q["seed"]) if q.get("seed") else None)
            except ValueError:
                return self.send_json(dict(error="Bad deck request."), 400)
            return self.send_json(a.train.deck(lambda path: ids[path]["id"] if path in ids else None, kind=q.get("kind") or None,
                                               opp=q.get("opp") or None, move=q.get("move") or None,
                                               only=q.get("only") or "dropped", n=n, seed=seed, usable=usable,
                                               pack=q.get("src") == "pack"))
        m = re.fullmatch(r"/api/punishes/(\w+)", p)
        if m:
            g = a.lib.by_id.get(m.group(1))
            if not g:
                return self.send_json(dict(error="That game isn't in your replay folder (it may have been moved or deleted)."), 404)
            why = support(g, a.me())
            if why:
                return self.send_json(dict(error=why), 400)
            import punish
            r = punish.punishes(g, analyse(g, a.me())["me"]["port"])
            return self.send_json(r, 400 if "error" in r else 200)
        m = re.fullmatch(r"/api/game/(\w+)/state", p)
        if m:
            g = a.lib.by_id.get(m.group(1))
            if not g:
                return self.send_json(dict(error="That game isn't in your replay folder (it may have been moved or deleted)."), 404)
            f = int(parse_qs(u.query).get("f", ["0"])[0])
            return self.send_json(game_state(g, a.me(), f))
        m = re.fullmatch(r"/api/job/(\w+)", p)
        if m:
            j = a.jobs.jobs.get(m.group(1))
            return self.send_json(j or dict(error="unknown job"), 200 if j else 404)
        m = re.fullmatch(r"/api/branch/([\w]+)/(\d+)\.slp", p)
        if m:
            hit = next((HOME / "branches" / m.group(1)).glob(f"branch_*_{m.group(2)}.slp"), None)
            only = parse_qs(u.query).get("only")
            if hit and only:
                b = only_player(hit.read_bytes(), int(only[0]))
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
                return
            return self.send_file(hit or "/nonexistent", "application/octet-stream")
        if p.startswith("/gamefiles/"):
            from urllib.parse import unquote
            name = unquote(p[len("/gamefiles/"):])
            if not a.iso or name not in a.iso.files:
                return self.send_json(dict(error="not in the game files"), 404)
            b = a.iso.read(name)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Last-Modified", time.strftime("%a, %d %b %Y %H:%M:%S GMT", time.gmtime(a.iso.mtime)))
            self.send_header("Cache-Control", "max-age=86400")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(b)
            return
        # static
        if p in ("/", "/index.html"):
            return self.send_file(WEB / "index.html", "text/html; charset=utf-8")
        f = (WEB / p.lstrip("/")).resolve()
        if WEB.resolve() in f.parents and f.is_file():
            return self.send_file(f)
        if p.startswith("/viewer/") and p.rstrip("/") == "/viewer":
            return self.send_file(WEB / "viewer" / "embed.html", "text/html")
        return self.send_json(dict(error="not found"), 404)

    def route_post(self):
        a = self.app
        p = urlparse(self.path).path
        if p == "/api/config":
            b = self.body()
            if "replay_dir" in b:
                d = os.path.expanduser(b["replay_dir"])
                if not Path(d).is_dir():
                    return self.send_json(dict(error="That folder doesn't exist."), 400)
                a.cfg["replay_dir"] = d
                a.lib.rescan(d)
            if "me" in b:
                if b["me"] != a.cfg.get("me"):    # decision points, ports and reviews are per player
                    _game_cache.clear()
                    a.jobs.reviews.clear()
                    a.pattern_cache.clear()
                a.cfg["me"] = b["me"]
            if "iso" in b:
                iso, src, path = find_iso(dict(iso=os.path.expanduser(b["iso"])))
                if iso is None or src != "your setting":
                    return self.send_json(dict(error="That file isn't an NTSC 1.02 Melee ISO."), 400)
                a.cfg["iso"] = path
                a.iso, a.iso_from, a.iso_path = iso, src, path
            save_config(a.cfg)
            return self.send_json(dict(ok=True))
        m = re.fullmatch(r"/api/job/(\w+)/cancel", p)
        if m:
            return self.send_json(dict(ok=a.jobs.cancel(m.group(1))))
        if p == "/api/rescan":
            a.lib.rescan(a.cfg["replay_dir"])
            return self.send_json(dict(ok=True))
        if p == "/api/branch":
            b = self.body()
            g = a.lib.by_id.get(b.get("game"))
            if not g:
                return self.send_json(dict(error="That game isn't in your replay folder (it may have been moved or deleted)."), 404)
            why = support(g, a.me()) or sim_note(g["path"])
            if why:
                return self.send_json(dict(error=why), 400)
            an = analyse(g, a.me())
            defend = None
            if b.get("defend"):
                # punish practice: the master's tries against the same opponent options
                try:
                    defend, frame = a.spec(g, an, b["defend"])
                except (ValueError, KeyError, TypeError) as e:
                    return self.send_json(dict(error=str(e) if isinstance(e, ValueError) else "Bad practice request."), 400)
            else:
                frame = int(b["frame"])
            frame = max(0, min(frame, an["last"] - 2))
            job = a.jobs.submit("branch", g, an, frame=frame, k=min(32, int(b.get("k", 16))), horizon=int(b.get("horizon", 0)),
                                **(dict(defend=defend) if defend else {}))
            return self.send_json(job)
        if p == "/api/live":
            b = self.body()
            g = a.lib.by_id.get(b.get("game"))
            if not g:
                return self.send_json(dict(error="That game isn't in your replay folder (it may have been moved or deleted)."), 404)
            why = support(g, a.me()) or sim_note(g["path"])
            if why:
                return self.send_json(dict(error=why), 400)
            an = analyse(g, a.me())
            lab = b.get("lab")
            lead = max(10, min(60, int(b.get("lead", 60))))
            frame = max(60 - 123, min(int(lab["at"]) + 1 if lab else int(b["frame"]), an["last"] - 2))
            script = None
            fl = b.get("follow") or {}
            if a.scripted_player and not lab and re.fullmatch(r"\w+", str(fl.get("job", ""))) and str(fl.get("try", "")).isdigit():
                # testing without a controller: your side presses the followed try's inputs, through the
                # same pad conversion the page's controller goes through (live.json_from_pad)
                hit = next((HOME / "branches" / fl["job"]).glob(f"branch_*_{fl['try']}.slp"), None)
                if hit:
                    script = {an["me"]["port"]: str(hit)}
            defend = None
            if b.get("defend") and not lab:
                # punish practice: the opponent's DI, tech and getup from one of your hits (or their slow move) on
                try:
                    defend, frame = a.spec(g, an, b["defend"])
                except (ValueError, KeyError, TypeError) as e:
                    return self.send_json(dict(error=str(e) if isinstance(e, ValueError) else "Bad practice request."), 400)
                lead = max(lead, frame - defend["start"] + 30)
                if a.scripted_player and script is None:
                    # testing without a controller: your side presses what you pressed in the real game
                    script = {an["me"]["port"]: g["path"]}
            sess = a.start_live(g, an, frame, lab=lab, lead=lead, script=script, defend=defend,
                                keep=b.get("keep") if isinstance(b.get("keep"), str) else None)
            return self.send_json(dict(sess.status(), id=sess.id, bot_kind=sess.bot_kind))
        m = re.fullmatch(r"/api/live/(\w+)/(pad|go|stop)", p)
        if m:
            sess = a.live.get(m.group(1))
            if sess is None:
                return self.send_json(dict(error="That attempt is over; start again."), 404)
            b = self.body()
            if m.group(2) == "pad":
                from live import pad_from_json
                sess.set_pad(pad_from_json(b))
            elif m.group(2) == "go":
                sess.go(float(b.get("speed", 1.0)))
            else:
                sess.stop()
            return self.send_json(dict(ok=True))
        if p == "/api/test":
            b = self.body()
            g = a.lib.by_id.get(b.get("game"))
            if not g:
                return self.send_json(dict(error="That game isn't in your replay folder (it may have been moved or deleted)."), 404)
            why = support(g, a.me()) or sim_note(g["path"])
            if why:
                return self.send_json(dict(error=why), 400)
            an = analyse(g, a.me())
            frame = max(0, min(int(b["frame"]), an["last"] - 2))
            src = "you" if b.get("you") else "try"
            if src == "try" and not (re.fullmatch(r"\w+", str(b.get("job", ""))) and str(b.get("try", "")).isdigit()):
                return self.send_json(dict(error="bad try"), 400)
            return self.send_json(a.jobs.submit("test", g, an, frame=frame, k=min(48, int(b.get("k", 32))), source=src,
                                                from_job=b.get("job"), from_try=b.get("try"), label=b.get("label")))
        if p == "/api/earlier":
            b = self.body()
            g = a.lib.by_id.get(b.get("game"))
            if not g:
                return self.send_json(dict(error="That game isn't in your replay folder (it may have been moved or deleted)."), 404)
            why = support(g, a.me()) or sim_note(g["path"])
            if why:
                return self.send_json(dict(error=why), 400)
            an = analyse(g, a.me())
            frame = max(0, min(int(b["frame"]), an["last"] - 2))
            return self.send_json(a.jobs.submit("earlier", g, an, frame=frame, k=int(b.get("k", 8))))
        if p == "/api/lab":
            b = self.body()
            g = a.lib.by_id.get(b.get("game"))
            if not g:
                return self.send_json(dict(error="That game isn't in your replay folder (it may have been moved or deleted)."), 404)
            why = support(g, a.me()) or sim_note(g["path"])
            if why:
                return self.send_json(dict(error=why), 400)
            an = analyse(g, a.me())
            at = max(0, min(int(b["at"]), an["last"] - 2))
            job = a.jobs.submit("lab", g, an, at=at, place=b["place"], states=b.get("states"), k=int(b.get("k", 6)),
                                horizon=int(b.get("horizon", 300)), from_job=b.get("from_job"),
                                from_try=b.get("from_try"), frame=b.get("frame"))
            return self.send_json(job)
        if p == "/api/patterns":
            b = self.body()
            me = a.me()
            char = b.get("char")
            games = [g for g in a.lib.games if not support(g, me) and not g.get("pack")
                     and any(pl.get("code") == me and (not char or pl["char_name"] == char) and value_path(pl["char"])
                             for pl in g["players"])][:int(b.get("n", 40))]
            if not games:
                return self.send_json(dict(error="No games to look at yet."), 400)
            key = (char, tuple(g["id"] for g in games))
            hit = a.jobs.jobs.get(a.pattern_cache.get(key, ""))
            if hit and hit["state"] in ("queued", "running", "loading", "done"):
                return self.send_json(hit)
            jid = uuid.uuid4().hex[:12]
            a.pattern_cache[key] = jid
            a.jobs.jobs[jid] = dict(id=jid, kind="patterns", state="queued", progress=0.0, message="Starting…",
                                    started=time.time(), char=char)
            a.jobs._n += 1
            a.jobs.q.put((0, a.jobs._n, jid, games, me))
            return self.send_json(a.jobs.jobs[jid])
        if p == "/api/review":
            b = self.body()
            g = a.lib.by_id.get(b.get("game"))
            if not g:
                return self.send_json(dict(error="That game isn't in your replay folder (it may have been moved or deleted)."), 404)
            why = support(g, a.me())
            if why:
                return self.send_json(dict(error=why), 400)
            an = analyse(g, a.me())
            if a.jobs.have_review(g, an):
                rv = a.jobs.reviews[g["id"]]
                live = lambda c: c.get("state") in ("done", "error") or a.jobs.jobs.get(c.get("job"), {}).get("state") in ("queued", "loading", "running")
                missing = [p_ for p_ in rv["points"] if p_["tag"] and not live((rv.get("compare") or {}).get(str(p_["frame"]), {}))]
                if sim_note(g["path"]):       # the simulator here can't replay this game: the review stands without them
                    missing = []
                if missing:   # reviewed by the pattern report, or comparisons lost with a restart
                    rv.setdefault("compare", {})
                    rv.setdefault("id", uuid.uuid4().hex[:12])   # (a review made inside another job has none)
                    for p_ in missing:
                        bj = a.jobs.submit("branch", g, an, frame=p_["frame"], k=16, horizon=-1, review=rv["id"])
                        rv["compare"][str(p_["frame"])] = dict(job=bj["id"], state="queued")
                    if rv["id"] in a.jobs.jobs:
                        a.jobs.jobs[rv["id"]]["compare"] = rv["compare"]
                return self.send_json({k: v for k, v in rv.items() if k != "eval_full"})
            me = an["me"]
            if not value_path(me["char"]):
                return self.send_json(dict(error=f"No review model for {me['char_name']} yet."), 400)
            going = next((j for j in list(a.jobs.jobs.values()) if j.get("kind") == "review" and j.get("game") == g["id"]
                          and j.get("state") in ("queued", "loading", "running")), None)
            if going:                             # the page was reopened while its review is under way
                return self.send_json(going)
            return self.send_json(a.jobs.submit("review", g, an))
        return self.send_json(dict(error="not found"), 404)


GPU_BUSY_MB = 4000   # another program holding this much of the card's memory is taken to be training or a game
GPU_NEED_MB = 3000   # what Drill's models need free


def gpu_snapshot():
    """(other programs on the card as [(pid, name, MiB)], free MiB, percent in use); None without nvidia-smi."""
    def q(what, fields):
        out = subprocess.run(["nvidia-smi", f"--query-{what}={fields}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return [[c.strip() for c in l.split(",")] for l in out.splitlines() if l.strip()]
    try:
        apps = []
        for r in q("compute-apps", "pid,used_memory,process_name"):
            if r[0].isdigit() and int(r[0]) != os.getpid():
                apps.append((int(r[0]), Path(r[2].split()[0]).name if len(r) > 2 and r[2] else "a program",
                             int(r[1]) if r[1].isdigit() else 0))
        g = q("gpu", "memory.free,utilization.gpu")[0]
        return apps, int(g[0]), int(g[1]) if g[1].isdigit() else 0
    except Exception:
        return None


SLOW = "Asking the master takes about a minute instead of a few seconds."


def choose_device(cuda, snap):
    """(device, note): the graphics card unless another program is really using it. A program that
    only holds a little memory there (a browser, a desktop) doesn't count: Drill used to give up the
    card for any of them, and nothing said so. note: why it is the processor, for the player."""
    if not cuda:
        return "cpu", f"Drill is running on the processor (no NVIDIA graphics card found). {SLOW}"
    if snap is None:
        return "cuda", None
    apps, free, util = snap
    big = max(apps, key=lambda a: a[2], default=None)
    if big and big[2] >= GPU_BUSY_MB:
        return "cpu", (f"Drill is running on the processor, because {big[1]} is using the graphics card "
                       f"({big[2] / 1024:.1f} GB). {SLOW} Close it and start Drill again to use the card.")
    if free < GPU_NEED_MB:
        return "cpu", (f"Drill is running on the processor, because the graphics card has only "
                       f"{free / 1024:.1f} GB free. {SLOW}")
    return "cuda", None


def old_sim_note():
    """Said once, on the status: this sim build can't replay every game (seeds.py)."""
    from rlvr.sim.melee_sim import has_frame_seeds
    return None if has_frame_seeds() else (
        "The simulator on this machine is an older build: games recorded with Slippi 3.20 or newer (and a few "
        "older ones) can't be played out until it is rebuilt (bash tools/build_native_sim.sh).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765, help="0: any free port (the one bound is printed)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--scripted-player", action="store_true",
                    help="testing without a controller: in live play, your side presses the inputs of the "
                         "master's try being followed")
    ap.add_argument("--device", default=None,
                    help="cuda or cpu (default: cuda if available and no other program is using it, else cpu)")
    a = ap.parse_args()
    import torch
    if a.device:
        dev, note = a.device, None if a.device != "cpu" else f"Drill was started on the processor (--device cpu). {SLOW}"
    else:
        cuda = torch.cuda.is_available()
        dev, note = choose_device(cuda, gpu_snapshot() if cuda else None)
    # played-out tries are only reachable from the server run that made them (and a page still open on
    # it): drop the ones more than a day old
    for d in (HOME / "branches").glob("*"):
        if d.is_dir() and time.time() - d.stat().st_mtime > 86400:
            shutil.rmtree(d, ignore_errors=True)
    Handler.app = App(dev)
    Handler.app.scripted_player = a.scripted_player
    Handler.app.device_note = note
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"Drill is running: open http://localhost:{srv.server_address[1]}  (models on {dev})", flush=True)
    for n in (note, sim_note() or old_sim_note()):
        if n:
            print(n, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
