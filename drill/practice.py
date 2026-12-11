#!/usr/bin/env python3
"""Punish practice across all of the player's games: the situations to practise, what the player
did in each in the real game, and a log of practice reps.

Three kinds of situation, each a frame in a recorded game where the player had a punish to take:
  techchase  the player's hit puts the opponent on the floor (tech or no tech)
  followup   the player's hit leaves them in hitstun with the player free in time to hit again
  missed     the opponent commits to something slow next to the player, who is free to act:
             a roll, a spot dodge, a missed grab, a smash attack that doesn't hit
For each: `out` = what the player did then: "punished" (hit them before they could act), "late"
(hit them after they could), "none".

Not every such frame is a punish that was there to take. A grade says so: the master plays the
situation several times against the practice opponent (the server does this in the background,
serve.App._grade_loop) and the share of tries it punishes is kept. A "real drop" is a situation the
player didn't punish and the master usually does.

  python3 drill/practice.py --dir ~/Slippi --code "WAVE#666" [--jobs 6]     # build / refresh the index
  python3 drill/practice.py --stats                                        # print what the index holds
"""
import argparse, collections, json, os, random, sys, threading, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "tools")]

VERSION = 3                      # of the index: bump when situations() changes
KINDS = dict(
    techchase=dict(name="Tech chases", blurb="Your hit puts them on the floor. Cover the tech or the getup.", air="fall"),
    followup=dict(name="Follow-ups", blurb="Your hit lands and you are free in time. Hit them again before they get out.", air="bot"),
    missed=dict(name="Openings", blurb="They roll, spot dodge, miss a grab or whiff a smash next to you. Punish it.", air="bot"),
)
CHAR_NAMES = {"CPTFALCON": "Captain Falcon", "DK": "Donkey Kong", "GAMEANDWATCH": "Mr. Game & Watch", "ICE_CLIMBERS": "Ice Climbers",
              "JIGGLYPUFF": "Jigglypuff", "YLINK": "Young Link", "DOC": "Dr. Mario", "GANONDORF": "Ganondorf", "ZELDA": "Zelda",
              "SHEIK": "Sheik", "MEWTWO": "Mewtwo", "ROY": "Roy", "PICHU": "Pichu", "PIKACHU": "Pikachu"}
ROLL, SPOT = (233, 234), (235,)
GRAB, GRAB_OK = (212, 214), (213, 215)
SMASH = tuple(range(58, 65))
SHIELD_STUN = 181
FOLLOWUP_MIN_ADV = 3             # frames the player is free before they are, for a follow-up to count as one
MISSED_MIN_FRAMES = 8            # frames the player is free while they are still stuck
MOVING = ("dash", "walk", "run", "wavedash", "waveland", "jump", "double jump", "crouch", "shield", "turn", "fall",
          "land", "air dodge", "roll", "spot dodge", "wait", "platform drop", "fast fall")
STRICT = ("followup",)           # kinds where a situation the master rarely punishes is left out of the decks
REAL = 0.5                       # a real drop: the master punishes at least this share of its tries
GRADE_CAP = 1000                 # situations graded per kind at most ...
GRADE_REAL = 150                 # ... or until this many real drops are known for it


def char_name(c):
    return CHAR_NAMES.get(c, (c or "?").replace("_", " ").title())


def punish_path(label):
    """A try's phrase ("dash in → jump in → down air → shine") cut after its first attack: how the
    master got to the hit ("dash in → jump in → down air")."""
    out = []
    for part in (label or "").split(" → "):
        out.append(part)
        if not part.startswith(MOVING) or part.startswith("jump-cancel"):
            break
    return " → ".join(out) or None


def floor_option(m):
    """Their choice on the floor after this hit, as one label."""
    fl = m.get("floor")
    if fl == "tech roll":
        return f"tech {m.get('floor_dir') or 'roll'}"
    if fl == "missed tech":
        g = m.get("getup")
        if g == "getup roll":
            return f"no tech, roll {m.get('getup_dir') or '?'}"
        return f"no tech, {g}" if g else "no tech"
    return fl


def _runs(mask):
    """[a, b) index pairs of the True runs of a boolean array."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist())


def openings(game, me):
    """The `missed` kind: one dict per slow thing the opponent did within reach of the player while
    the player was free. Read from the frames, not from conversions."""
    M, O = game["players"][me], game["players"][1 - me]
    frames, n = game["frames"], len(game["frames"])
    out = []
    groups = (("roll", ROLL), ("spot dodge", SPOT), ("grab", GRAB), ("smash", SMASH))
    for what, states in groups:
        for a, b in _runs(np.isin(O.st, states)):
            if frames[a] < 0 or b >= n - 2:
                continue
            if what == "grab" and O.st[b] in GRAB_OK:
                continue                                    # the grab connected
            fr = np.flatnonzero(O.free[a:min(n, a + 120)])
            if not len(fr):
                continue
            e = a + int(fr[0])                              # their first free frame
            mf = np.flatnonzero(M.free[a:e])
            if not len(mf):
                continue
            t0 = a + int(mf[0])                             # the player's first free frame during it
            avail = e - t0
            if avail < MISSED_MIN_FRAMES:
                continue
            dx, dy = float(O.x[e - 1] - M.x[t0]), float(O.y[e - 1] - M.y[t0])
            if abs(dy) > 30 or (dx * dx + dy * dy) ** 0.5 > min(70.0, 12 + 1.6 * avail):
                continue                                    # out of reach in the time there was
            hi = min(n - 1, e + 40)
            took = np.flatnonzero(np.diff(M.pct[a:min(n, e + 10)]) > 0)
            name = what
            if what == "smash":
                if len(took):
                    continue                                # it hit
                name = "smash on shield" if (M.st[a:e] == SHIELD_STUN).any() else "smash whiff"
            elif what == "grab":
                if ((M.st[a:b + 2] >= 223) & (M.st[a:b + 2] <= 232)).any():
                    continue
                name = "missed grab"
            elif what == "roll":
                name = "roll in" if abs(O.x[b - 1] - M.x[a]) < abs(O.x[a] - M.x[a]) or (O.x[b - 1] - M.x[a]) * (O.x[a] - M.x[a]) < 0 else "roll away"
            if len(took) and what != "smash":
                continue                                    # the player was hit during it: no opening
            hits = np.flatnonzero(np.diff(O.pct[a:hi + 1]) > 0)
            if len(hits):
                h = a + int(hits[0]) + 1
                res = "punished" if not O.free[a:h].any() else ("late" if h <= e + 20 else "none")
            else:
                res = "none"
            dmg = float(np.clip(np.diff(O.pct[a:min(n, e + 180)]), 0, None).sum()) if res != "none" else 0.0
            out.append(dict(start=int(frames[a]), kind="missed", move=name, pct=round(float(O.pct[a]), 1), out=res,
                            their=None, dmg=round(dmg, 1), free_at=int(frames[t0]), adv=int(avail)))
    out.sort(key=lambda r: r["start"])
    return out


def from_conversions(r):
    """The techchase and followup situations in one game_conversions result."""
    out = []
    for c in r["conversions"]:
        if c["by"] != "me" or c.get("laser_only"):
            continue
        mv = c["moves"]
        for k, m in enumerate(mv):
            if m.get("name") == "laser" or m.get("script_start") is None or m.get("attacker_free") is None:
                continue
            last = k + 1 == len(mv)
            if last and c.get("did_kill"):
                continue
            after = round(sum(x["damage"] for x in mv[k + 1:]), 1)
            base = dict(start=int(m["script_start"]), move=m["name"], pct=round(float(m.get("victim_pct") or 0), 1), dmg=after)
            if m.get("floor") in ("missed tech", "tech in place", "tech roll"):
                if last:
                    res = "none"
                else:
                    fe = m.get("floor_end")
                    res = "punished" if fe is None or mv[k + 1]["frame"] <= fe else "late"
                out.append(dict(base, kind="techchase", out=res, their=floor_option(m)))
            elif "floor" not in m:
                esc = m.get("escape")
                adv = None if esc is None else esc - m["attacker_free"]
                if adv is not None and adv < FOLLOWUP_MIN_ADV:
                    continue                                # they were free first: nothing to follow up
                res = "none" if last else ("punished" if m.get("next_true") else "late")
                out.append(dict(base, kind="followup", out=res, their=None, adv=adv))
    return out


def game_situations(path, code=None, port=None):
    """One game's index row: dict(path, key, me, opp, stage, date, items=[...]) or dict(path, key, skip)."""
    from conversions import game_conversions
    st = os.stat(path)
    key = f"{st.st_mtime_ns}|{st.st_size}|{VERSION}"
    extra = {}

    def grab(game, me):
        extra["openings"] = openings(game, me) if me is not None else []
    r = game_conversions(path, code=code, port=port, extra=grab)
    if "skip" in r:
        return dict(path=str(path), key=key, skip=r["skip"])
    if r.get("ics") or r.get("me") is None:
        return dict(path=str(path), key=key, skip="not indexed")
    me, opp = r["players"][r["me"]], r["players"][1 - r["me"]]
    items = from_conversions(r) + extra.get("openings", [])
    items.sort(key=lambda i: i["start"])
    return dict(path=str(path), key=key, me=me["char"], opp=opp["char"], stage=r["stage"], date=(r.get("start_at") or "")[:10],
                last=r["last_frame"], items=items)


def _work(args):
    try:
        return game_situations(*args)
    except Exception as e:
        st = os.stat(args[0])
        return dict(path=str(args[0]), key=f"{st.st_mtime_ns}|{st.st_size}|{VERSION}", skip=f"error: {type(e).__name__}: {str(e)[:120]}")


class Index:
    """Every game's situations, kept in <home>/train/index.jsonl and built in the background."""

    def __init__(self, home):
        self.dir = Path(home) / "train"
        self.path = self.dir / "index.jsonl"
        self.log_path = self.dir / "reps.jsonl"
        self.grade_path = self.dir / "grades.jsonl"
        self.grades = {}             # "path|start" -> dict(p, n, hit, dmg, hits, kills, first, label) or dict(error)
        self.lock = threading.Lock()
        self.rows = {}               # path -> row
        self.wanted = 0
        self.looked = False          # build() has been given the library's games at least once
        self.building = False
        self._stats = None
        self.reps = []
        try:
            for line in open(self.path):
                r = json.loads(line)
                self.rows[r["path"]] = r
        except (OSError, ValueError):
            pass
        try:
            self.reps = [json.loads(line) for line in open(self.log_path)]
        except (OSError, ValueError):
            pass
        try:
            for line in open(self.grade_path):
                g = json.loads(line)
                self.grades[g.pop("key")] = g
        except (OSError, ValueError):
            pass

    # ── building ──
    def build(self, paths, code, jobs=4, block=False, packs=()):
        """Index the games in `paths` (newest first) that aren't indexed yet, in the background.
        packs: the paths among them that are practice-pack games (packs.py: bots played them)."""
        packs = set(map(str, packs))
        todo = []
        for p in paths:
            try:
                st = os.stat(p)
            except OSError:
                continue
            row = self.rows.get(str(p))
            if row is None or row.get("key") != f"{st.st_mtime_ns}|{st.st_size}|{VERSION}":
                todo.append(str(p))
        with self.lock:
            keep = set(map(str, paths))
            self.rows = {p: r for p, r in self.rows.items() if p in keep and r.get("key", "").endswith(f"|{VERSION}")}
            self.wanted = len(keep)
            self.looked = True
            self._stats = None
            if self.building or not todo:
                return len(todo)
            self.building = True

        def run():
            from concurrent.futures import ProcessPoolExecutor
            import multiprocessing as mp
            try:
                self.dir.mkdir(parents=True, exist_ok=True)
                with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as ex:
                    done = 0
                    for row in ex.map(_work, [(p, code, None) for p in todo], chunksize=4):
                        row["pack"] = row["path"] in packs
                        with self.lock:
                            self.rows[row["path"]] = row
                            self._stats = None
                        done += 1
                        if done % 200 == 0:
                            self.save()
                self.save()
            finally:
                self.building = False
        if block:
            run()
        else:
            threading.Thread(target=run, daemon=True).start()
        return len(todo)

    def save(self):
        with self.lock:
            rows = list(self.rows.values())
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        os.replace(tmp, self.path)

    # ── reading ──
    def items(self, pack=False):
        """(row, item) over every indexed situation in the player's own games (pack=True: in the
        practice-pack games instead)."""
        with self.lock:
            rows = [r for r in self.rows.values() if bool(r.get("pack")) == pack]
        for r in rows:
            for it in r.get("items", ()):
                yield r, it

    # ── grades: what the master does in a situation ──
    def grade_of(self, path, it):
        g = self.grades.get(f"{path}|{it['start']}")
        return g if g and "error" not in g else None

    def set_grade(self, path, start, grade):
        with self.lock:
            self.grades[f"{path}|{start}"] = grade
            self._stats = None
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            with open(self.grade_path, "a") as fh:
                fh.write(json.dumps(dict(grade, key=f"{path}|{start}")) + "\n")
        except OSError:
            pass

    def grading(self):
        """Per kind: dict(graded, real, done)."""
        out = {}
        for kind in KINDS:
            graded = real = 0
            for r, it in self.items():
                if it["kind"] != kind or it["out"] == "punished":
                    continue
                g = self.grades.get(f"{r['path']}|{it['start']}")
                if g is None:
                    continue
                graded += 1
                real += "error" not in g and g["p"] / g["n"] >= REAL
            out[kind] = dict(graded=graded, real=real, done=graded >= GRADE_CAP or real >= GRADE_REAL)
        return out

    def next_ungraded(self, usable=None):
        """(row, item): the next situation to grade: one the player didn't punish, from the kind
        with the fewest graded so far; within it the move whose graded situations were most often
        real drops (a move starts at one in three, so each gets looked at), newest games first.
        None when every kind has enough."""
        state = self.grading()
        with self.lock:
            rows = sorted((r for r in self.rows.values() if not r.get("pack")), key=lambda r: r.get("date") or "", reverse=True)
        for kind in sorted((k for k in KINDS if not state[k]["done"]), key=lambda k: state[k]["graded"]):
            seen = collections.defaultdict(lambda: [0, 0])          # move -> [graded, real]
            first = {}                                               # move -> its newest ungraded situation
            for r in rows:
                ok = None
                for it in r.get("items", ()):
                    if it["kind"] != kind or it["out"] == "punished":
                        continue
                    g = self.grades.get(f"{r['path']}|{it['start']}")
                    if g is not None:
                        seen[it["move"]][0] += 1
                        seen[it["move"]][1] += "error" not in g and g["p"] / g["n"] >= REAL
                    elif it["move"] not in first and 0 <= it["start"] <= r.get("last", 1 << 30) - 120:
                        if ok is None:
                            ok = usable is None or usable(r["path"])
                        if ok:
                            first[it["move"]] = (r, it)
            if first:
                prior = lambda m: (seen[m][1] + 1) / (seen[m][0] + 3)
                return first[max(first, key=lambda m: (prior(m), -list(first).index(m)))]
        return None

    def stats(self, gid=None):
        with self.lock:
            if self._stats is not None:
                return self._stats
            indexed, wanted, building = len(self.rows), self.wanted, self.building or not self.looked
            n_pack = sum(1 for r in self.rows.values() if r.get("pack"))
        kinds = []
        for kind, meta in KINDS.items():
            its = [(r, it) for r, it in self.items() if it["kind"] == kind]
            if not its:
                continue
            c = collections.Counter(it["out"] for _, it in its)

            def split(keyf, namef=None, top=12, floor=20):
                g = collections.defaultdict(list)
                for r, it in its:
                    g[keyf(r, it)].append(it["out"] == "punished")
                rows = [dict(key=k, name=namef(k) if namef else k, total=len(v), rate=round(sum(v) / len(v), 3))
                        for k, v in g.items() if k is not None and len(v) >= floor]
                return sorted(rows, key=lambda x: -x["total"])[:top]
            row = dict(kind=kind, name=meta["name"], blurb=meta["blurb"], total=len(its), punished=c["punished"], late=c["late"],
                       none=c["none"], rate=round(c["punished"] / len(its), 3),
                       by_opp=[dict(char=x["key"], **{k: v for k, v in x.items() if k != "key"}) for x in split(lambda r, it: r["opp"], char_name)],
                       by_move=[dict(move=x["key"], total=x["total"], rate=x["rate"]) for x in split(lambda r, it: it["move"])])
            gr = self.grading()[kind]
            row.update(graded=gr["graded"], real=gr["real"], grading=not gr["done"])
            pk = collections.Counter(r["opp"] for r, it in self.items(pack=True) if it["kind"] == kind)
            row["packs"] = [dict(char=c, name=char_name(c), total=n) for c, n in sorted(pk.items(), key=lambda t: char_name(t[0]))]
            if kind == "techchase":
                row["by_their"] = [dict(their=x["key"], total=x["total"], rate=x["rate"]) for x in split(lambda r, it: it.get("their"))]
            kinds.append(row)
        out = dict(ready=not building and indexed >= wanted, indexed=indexed - n_pack, games=max(0, wanted - n_pack),
                   kinds=kinds, practice=self.practice())
        if not building:
            with self.lock:
                self._stats = out
        return out

    def weights(self, opp):
        """How often this character took each floor option against the player: {"tech": {...}, "getup": {...}}."""
        tech, getup = collections.Counter(), collections.Counter()
        for r, it in self.items():
            t = it.get("their")
            if it["kind"] != "techchase" or r["opp"] != opp or not t:
                continue
            if t.startswith("tech "):
                tech[{"tech in place": "in place", "tech in": "in", "tech away": "away"}.get(t, "in place")] += 1
            else:
                tech["miss"] += 1
                g = {"no tech, get up": "stand", "no tech, getup attack": "attack", "no tech, roll in": "in", "no tech, roll away": "away"}.get(t)
                if g:
                    getup[g] += 1
        return dict(tech=dict(tech) if sum(tech.values()) >= 30 else {}, getup=dict(getup) if sum(getup.values()) >= 30 else {})

    def deck(self, gid, kind=None, opp=None, move=None, only="dropped", n=30, seed=None, usable=None, pack=False):
        """n situations to practise, from many games. gid: path -> the server's game id (None: the
        game isn't in the library). usable: path -> bool (the game can be played here). pack: from
        the practice-pack games (every situation in them: what the bot did there is not a drop)."""
        pool = []
        if pack:
            only = "all"
        for r, it in self.items(pack=pack):
            if kind and it["kind"] != kind:
                continue
            if opp and r["opp"] != opp:
                continue
            if move and it["move"] != move:
                continue
            if only == "dropped" and it["out"] == "punished":
                continue
            if it["start"] < 0 or it["start"] > r.get("last", 1 << 30) - 120:
                continue
            pool.append((r, it))
        rng = random.Random(seed)
        rng.shuffle(pool)
        if only == "dropped":
            # real drops first (the master usually punishes them), then the ones nobody has looked at,
            # then the ones the master rarely punishes. Those are left out for follow-ups, where the
            # master either punishes nearly always or never (nothing was there). For tech chases and
            # openings its rate says less: it guesses the tech, and it is slow to punish a roll (22%
            # of tries whether the player had 10 frames or 30), so a low rate is no proof.
            key = lambda x: f"{x[0]['path']}|{x[1]['start']}"
            rate = lambda x: (lambda g: None if g is None else g["p"] / g["n"])(self.grade_of(x[0]["path"], x[1]))
            real = [x for x in pool if (rate(x) or 0) >= REAL]
            rest = [x for x in pool if key(x) in self.grades and (rate(x) or 0) < REAL and x[1]["kind"] not in STRICT]
            pool = real + [x for x in pool if key(x) not in self.grades] + rest
        out = []
        for r, it in pool:
            if len(out) >= n:
                break
            g = gid(r["path"])
            if g is None or (usable is not None and not usable(r["path"])):
                continue
            out.append(dict(id=f"{g}:{it['start']}", game=g, start=it["start"], kind=it["kind"], move=it["move"], pct=it["pct"],
                            opp=r["opp"], opp_name=char_name(r["opp"]), me=r["me"], stage=r["stage"], date=r["date"],
                            air=KINDS[it["kind"]]["air"], master=self.grade_of(r["path"], it), pack=bool(r.get("pack")),
                            original=dict(outcome=it["out"], their=it.get("their"), damage_after=it.get("dmg", 0.0))))
        return dict(total=len(pool), real=len(real) if only == "dropped" else None, items=out)

    def find(self, path, start):
        with self.lock:
            r = self.rows.get(str(path))
        return next((it for it in (r or {}).get("items", ()) if it["start"] == start), None)

    # ── the practice log ──
    def log(self, rep):
        rep = dict(rep, t=int(time.time()))
        with self.lock:
            self.reps.append(rep)
            self._stats = None
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a") as fh:
                fh.write(json.dumps(rep) + "\n")
        except OSError:
            pass

    def practice(self):
        with self.lock:
            reps = list(self.reps)
        by = {}
        for kind in KINDS:
            rs = [r for r in reps if r.get("kind") == kind]
            if rs:
                p = sum(r.get("verdict") == "punished" for r in rs)
                by[kind] = dict(reps=len(rs), punished=p, rate=round(p / len(rs), 3))
        return dict(reps=len(reps), by_kind=by, recent=reps[-20:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir")
    ap.add_argument("--code")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--home", default=os.environ.get("COACH_HOME") or os.environ.get("DRILL_HOME") or str(Path.home() / ".cache" / "mimic-coach"))
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    ix = Index(a.home)
    if a.dir:
        paths = sorted(Path(a.dir).expanduser().rglob("*.slp"), key=lambda p: p.name, reverse=True)
        t = time.time()
        todo = ix.build(paths, a.code, jobs=a.jobs, block=True)
        print(f"indexed {todo} games in {time.time() - t:.0f} s ({len(ix.rows)} rows)")
    s = ix.stats()
    skips = collections.Counter((r.get("skip") or "ok").split(":")[0] for r in ix.rows.values())
    print(f"{s['indexed']} games: " + ", ".join(f"{k} {v}" for k, v in skips.most_common()))
    for k in s["kinds"]:
        print(f"\n{k['name']}: {k['total']}  punished {k['punished']} ({100 * k['rate']:.0f}%), late {k['late']}, none {k['none']}")
        for key, col in (("by_opp", "name"), ("by_move", "move"), ("by_their", "their")):
            if k.get(key):
                print("   " + ";  ".join(f"{x[col]} {x['total']} ({100 * x['rate']:.0f}%)" for x in k[key][:10]))


if __name__ == "__main__":
    main()
