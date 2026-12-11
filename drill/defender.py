#!/usr/bin/env python3
"""The opponent in punish practice: a policy over the whole rep. Every time they are hit they hold
a chosen DI; every time they land in tumble they take a chosen tech (the sim forces it, whatever is
pressed: MeleeSim.send(tech=)); after a missed tech they take a chosen getup. Whenever `step`
returns no pad, someone else (the bot) plays them.

Also here: `Trace` (the frames of a rep), `verdict` (was the first hit a punish: did it land before
they could act) and `Ender` (when a rep is over).

  python3 drill/defender.py --study data/drill_punish/conv.jsonl --n 60    # do the options come out?

Frames: the sim returns frame f's state after the pads sent for f. `step` decides the pad for f + 1
from the state at f.
"""
import argparse, json, random, struct, sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "tools")]

DAMAGE = range(75, 92)
TUMBLE = 38
THROWN = range(239, 244)
GRABBED = range(223, 233)
BOUND, WAIT = (183, 191), (184, 192)
TECHS = {199: "in place", 200: "roll", 201: "roll"}
GETUPS = {186: "stand", 194: "stand", 187: "attack", 195: "attack", 188: "roll", 189: "roll", 196: "roll", 197: "roll"}
ROLLS = (200, 201, 188, 189, 196, 197)
FLOOR = set(BOUND) | set(TECHS)
A_BUTTON = 0x0100

DI = ("recorded", "none", "in", "away", "left", "right", "up", "down", "mix", "bot")
TECH = ("in place", "in", "away", "left", "right", "miss", "mix", "real", "bot")
GETUP = ("stand", "in", "away", "left", "right", "attack", "mix", "real", "bot")
AIR = ("fall", "bot")
MIX_DI = ("none", "in", "away")
MIX_TECH = ("in place", "in", "away", "miss")
MIX_GETUP = ("stand", "in", "away", "attack")


@dataclass
class View:
    """The fields of one post-frame payload read here (offsets = Slippi spec - 1)."""
    state: int
    x: float
    y: float
    facing: float
    pct: float
    stocks: int
    age: float
    f1: int
    f4: int
    airborne: bool
    hitlag: float

    @property
    def hitstun(self):
        return bool(self.f4 & 0x02)

    @classmethod
    def of(cls, p):
        return cls(struct.unpack_from(">H", p, 7)[0], *struct.unpack_from(">ffff", p, 9), p[0x20],
                   struct.unpack_from(">f", p, 0x21)[0], p[0x25], p[0x28], bool(p[0x2E]),
                   struct.unpack_from(">f", p, 0x48)[0] if len(p) >= 0x4C else 0.0)


def in_control(v):
    """Not being hit, thrown, held, on the floor or dying (a rep ends some frames into this)."""
    s = v.state
    return not (v.hitstun or v.hitlag > 0 or s in DAMAGE or s == TUMBLE or s in THROWN or s in GRABBED
                or 183 <= s <= 204 or s <= 10)


class Defender:
    """di / tech / getup / air: see DI, TECH, GETUP, AIR. first_di: the raw stick (x, y) the real
    opponent held on the hit the rep starts from, for di="recorded". weights: {"tech": {choice:
    weight}, "getup": {...}} for "real". edge: the stage's ledge x (past it they are left to the
    bot, to recover). events: what they did, [{frame, what, choice}]."""

    def __init__(self, Pad, di="recorded", tech="mix", getup="mix", air="fall", first_di=None, weights=None,
                 edge=None, seed=None):
        if di not in DI or tech not in TECH or getup not in GETUP or air not in AIR:
            raise ValueError("unknown practice option")
        self.Pad, self.di, self.tech, self.getup, self.air = Pad, di, tech, getup, air
        self.first_di, self.weights, self.edge = first_di, weights or {}, edge
        self.rng = random.Random(seed)
        self.events = []
        self.hits = 0
        self._in_hit = self._floored = self._up = False
        self._stick = (0, 0)
        self._tech = self._pick("tech", MIX_TECH, self.tech)
        self._getup = self._pick("getup", MIX_GETUP, self.getup)
        self._wait = 0
        self._roll = None           # (event, x at its start, attacker's x then): its side is named when it ends

    def _pick(self, what, mix, mode):
        if mode == "mix":
            return self.rng.choice(mix)
        if mode == "real":
            w = self.weights.get(what) or {}
            keys = [k for k in mix if w.get(k, 0) > 0]
            return self.rng.choices(keys, [w[k] for k in keys])[0] if keys else self.rng.choice(mix)
        return mode

    @staticmethod
    def _side(word, v, a):
        """in / away (relative to the attacker now) as -1 left, +1 right; left / right as is."""
        if word in ("left", "right"):
            return -1 if word == "left" else 1
        toward = 1 if a.x >= v.x else -1
        return toward if word == "in" else -toward

    def _new_hit(self, f, v, a):
        self.hits += 1
        mode = self.di
        if mode == "recorded":
            mode = "raw" if self.hits == 1 and self.first_di is not None else "mix"
        if mode == "mix":
            mode = self.rng.choice(MIX_DI)
        if mode == "raw":
            self._stick, name = tuple(self.first_di), "as it happened"
        elif mode in ("in", "away", "left", "right"):
            self._stick, name = (127 * self._side(mode, v, a), 0), mode
        elif mode in ("up", "down"):
            self._stick, name = (0, 127 if mode == "up" else -127), mode
        else:
            self._stick, name = (None if mode == "bot" else (0, 0)), mode
        self.events.append(dict(frame=f, what="di", choice=name))
        if self.hits > 1 or self._floored:        # a new knockdown may follow: new choices
            self._tech = self._pick("tech", MIX_TECH, self.tech)
            self._getup = self._pick("getup", MIX_GETUP, self.getup)
        self._floored = self._up = False
        self._wait = self.rng.randrange(0, 16) if self.getup in ("mix", "real") else 0

    def settle(self, v):
        """Name a roll still going on when the rep ends by the way it has moved so far."""
        if self._roll:
            ev, x0, ax = self._roll
            d = v.x - x0
            if abs(d) > 1:
                ev["choice"] = ev["choice"].replace("roll", "in" if d * (ax - x0) > 0 else "away")
            self._roll = None

    def tech_byte(self, v, a):
        """What the sim is told for this fighter this frame (MeleeSim.send(tech=))."""
        t = self._tech
        if t == "bot":
            return 0
        if t == "in place":
            return 1
        if t == "miss":
            return 4
        return 2 if self._side(t, v, a) * (1 if v.facing >= 0 else -1) > 0 else 3      # forward: the way they face

    def step(self, f, v, a):
        """(pad or None, tech byte) for frame f + 1, from the defender's and the attacker's state at f.
        None: not scripted this frame (the bot's pad stands)."""
        s = v.state
        pad, tb = None, self.tech_byte(v, a)
        if self._roll and s not in ROLLS:
            ev, x0, ax = self._roll
            d = v.x - x0
            if abs(d) > 1:
                ev["choice"] = ev["choice"].replace("roll", "in" if d * (ax - x0) > 0 else "away")
            self._roll = None
        if s in THROWN or (v.hitlag > 0 and s in DAMAGE):
            if not self._in_hit:
                self._new_hit(f, v, a)
            self._in_hit = True
            if self._stick is not None:
                pad = self.Pad(stick_x=self._stick[0], stick_y=self._stick[1])
            return pad, tb
        self._in_hit = False
        if s in FLOOR and not self._floored:
            self._floored = True
            ev = dict(frame=f, what="tech", choice="miss" if s in BOUND else ("tech in place" if s == 199 else "tech roll"))
            self.events.append(ev)
            if s in ROLLS:
                self._roll = (ev, v.x, a.x)
        if s in GETUPS and not self._up:
            self._up = True
            ev = dict(frame=f, what="getup", choice={"stand": "stand", "attack": "getup attack", "roll": "roll"}[GETUPS[s]])
            self.events.append(ev)
            if s in ROLLS:
                self._roll = (ev, v.x, a.x)
        off = self.edge is not None and (abs(v.x) > self.edge or v.y < -6)
        if s in DAMAGE or s == TUMBLE:
            if v.hitstun or (self.air == "fall" and not off and self.hits):
                pad = self.Pad()
        elif s in BOUND or s in TECHS:
            pad = self.Pad()
        elif s in WAIT:
            g = self._getup
            if g != "bot":
                pad = self.Pad()
                if self._wait > 0:
                    self._wait -= 1
                elif g == "stand":
                    pad.stick_y = 127
                elif g == "attack":
                    pad.button |= A_BUTTON
                else:
                    pad.stick_x = 127 * self._side(g, v, a)
        return pad, tb


# ── the frames of a rep, and what they amount to ───────────────────────────────────────────────

class Trace:
    """Both fighters' Views from the frame the player takes over."""

    def __init__(self):
        self.frames, self.me, self.opp = [], [], []

    def add(self, f, me, opp):
        self.frames.append(f)
        self.me.append(me)
        self.opp.append(opp)


def verdict(trace, events=()):
    """dict(verdict, hit_after, hits, true_hits, damage, kill, their): `punished` when the first hit
    after the takeover landed before they could act; `late` when it landed after; `missed` when
    there was none; `got hit` when the player was hit before hitting. "Could act" is conversions.py's
    rule, counted from their last landing on the floor (once down, they are committed)."""
    import numpy as np
    import decision_points as D
    O, M = trace.opp, trace.me
    n = len(O)
    if n < 2:
        return dict(verdict="missed", hit_after=None, hits=0, true_hits=0, damage=0.0, kill=False, their=list(events))
    st = np.array([v.state for v in O])
    hl = np.array([v.hitlag for v in O])
    can, _ = D.can_act(st, np.array([v.f1 for v in O]), np.array([v.f4 for v in O]), hl, np.array([v.age for v in O]))
    hs = np.array([v.hitstun for v in O])
    free = can | ((st >= 75) & (st <= 91) & ~hs & (hl <= 0))
    free &= ~((st >= 183) & (st <= 198))
    pct = np.array([v.pct for v in O])
    mine = np.array([v.pct for v in M])
    hits = [i for i in range(1, n) if pct[i] > pct[i - 1]]
    got = next((i for i in range(1, n) if mine[i] > mine[i - 1]), None)
    floor = [i for i in range(n) if st[i] in FLOOR and (i == 0 or st[i - 1] not in FLOOR)]
    true, prev = [], 0
    for h in hits:
        lo = max([prev] + [i for i in floor if i <= h])
        true.append(not free[lo:h].any())
        prev = h
    kill = any(b.stocks < a.stocks for a, b in zip(O, O[1:]))
    out = dict(hit_after=hits[0] if hits else None, hits=len(hits), true_hits=int(sum(true)),
               damage=round(float(np.clip(np.diff(pct), 0, None).sum()), 1), kill=bool(kill), their=list(events))
    if got is not None and (not hits or got < hits[0]):
        out["verdict"] = "got hit"
    elif not hits:
        out["verdict"] = "missed"
    else:
        out["verdict"] = "punished" if true[0] else "late"
    return out


class Ender:
    """When a rep is over: some frames after they got away, after a kill, or after the player was hit."""

    def __init__(self, away=60, after_kill=40, after_hit=30):
        self.away, self.after_kill, self.after_hit = away, after_kill, after_hit
        self.run = 0
        self.t_kill = self.t_hit = None
        self.prev = None
        self.why = None

    def step(self, me, opp):
        """True when the rep should end after this frame."""
        if self.prev is not None:
            pm, po = self.prev
            if opp.pct > po.pct:
                self.run = 0
            if me.pct > pm.pct and self.t_hit is None:
                self.t_hit = 0
            if (opp.stocks < po.stocks or opp.state <= 10) and self.t_kill is None:
                self.t_kill = 0
        self.prev = (me, opp)
        self.run = self.run + 1 if in_control(opp) else 0
        for name, t, cap in (("kill", self.t_kill, self.after_kill), ("you were hit", self.t_hit, self.after_hit)):
            if t is not None and t >= cap:
                self.why = name
                return True
        if self.t_kill is not None:
            self.t_kill += 1
        if self.t_hit is not None:
            self.t_hit += 1
        if self.run >= self.away and self.t_kill is None:
            self.why = "escaped"
            return True
        return False


# ── a check without the bot or the page: do the options come out? ──────────────────────────────

def play(slp, vic, att, start, defender, limit=260, rec=None):
    """Replay `slp` through `start`; then the defender follows its policy (holding nothing when it
    has no pad) and everyone else holds nothing. Returns {frame: (defender View, attacker View)}."""
    from pads import pad_from_pre
    from rlvr.sim.melee_sim import Pad
    from seeds import Seeds, open_sim
    from tools.sim_env_check import recorded
    pre, _ = rec or recorded(slp)
    sim, seed_of = open_sim(slp, Seeds.of(slp))
    pads = lambda f: [pad_from_pre(pre[(f, q, 0)]) if (f, q, 0) in pre else Pad() for q in range(4)]
    out = {}
    try:
        fr = sim.reset(initial_pads=pads(-123), seed=seed_of(-123))
        seen = None
        while fr is not None and fr.index < start:
            seen = fr.index
            fr = sim.step(pads(fr.index + 1), seed_of(fr.index + 1))
        if fr is None:
            raise RuntimeError(f"the sim's game ended at frame {seen}, before frame {start}")
        while fr is not None and fr.index < start + limit:
            v, a = View.of(fr.post[(vic, 0)]), View.of(fr.post[(att, 0)])
            out[fr.index] = (v, a)
            pad, tb = defender.step(fr.index, v, a)
            wire = [Pad(), Pad(), Pad(), Pad()]
            if pad is not None:
                wire[vic] = pad
            tech = [0, 0, 0, 0]
            tech[vic] = tb
            fr = sim.step(wire, seed_of(fr.index + 1), tech=tech)
    finally:
        sim.close()
    return out


def _study_one(args):
    from rlvr.sim.melee_sim import Pad
    from tools.sim_env_check import recorded
    slp, vic, att, start, tag = args
    rows = []
    try:
        rec = recorded(slp)
        for di in ("none", "in", "away"):
            for tech in ("in place", "in", "away", "miss"):
                getups = ("stand", "in", "away", "attack") if tech == "miss" and di == "none" else ("bot",)
                for gu in getups:
                    d = Defender(Pad, di=di, tech=tech, getup=gu, air="fall", seed=0)
                    views = play(slp, vic, att, start, d, rec=rec)
                    ev = {e["what"]: e["choice"] for e in d.events}
                    died = any(v.state <= 10 for v, _ in views.values())
                    rows.append(dict(di=di, tech=tech, getup=gu, did=ev, died=died, hits=d.hits))
        return dict(tag=tag, rows=rows)
    except Exception as e:
        return dict(tag=tag, error=f"{type(e).__name__}: {str(e)[:160]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", required=True, help="conv.jsonl: sample floor situations from it")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out")
    a = ap.parse_args()
    import collections
    from concurrent.futures import ProcessPoolExecutor
    ev = []
    for line in open(a.study):
        g = json.loads(line)
        if g.get("ics"):
            continue                                    # the sim doesn't play Ice Climbers games
        vic, att = g["players"][1 - g["me"]]["port"], g["players"][g["me"]]["port"]
        for c in g["conversions"]:
            for m in c["moves"] if c["by"] == "me" else ():
                if m.get("floor") in ("missed tech", "tech in place", "tech roll"):
                    ev.append((g["path"], vic, att, m["script_start"], f"{Path(g['path']).name}:{m['script_start']}:{m['name']}:{m['victim_pct']:.0f}%"))
    random.Random(a.seed).shuffle(ev)
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(_study_one, ev[:a.n]))
    if a.out:
        with open(a.out, "w") as fh:
            for r in res:
                fh.write(json.dumps(r) + "\n")
    errs = [r for r in res if "error" in r]
    print(f"{len(res)} situations, {len(errs)} errors")
    for r in errs[:5]:
        print("  ", r["tag"], r["error"])
    want = {"in place": "tech in place", "in": "tech in", "away": "tech away", "miss": "miss"}
    tally = collections.defaultdict(collections.Counter)
    for r in res:
        for row in r.get("rows", ()):
            did = row["did"]
            if "tech" not in did:
                tally[f"tech {row['tech']}"]["died" if row["died"] else "no floor"] += 1
                continue
            tally[f"tech {row['tech']}"]["ok" if did["tech"] == want[row["tech"]] else f"got {did['tech']}"] += 1
            if row["getup"] != "bot":
                g = {"stand": "stand", "attack": "getup attack"}.get(row["getup"], row["getup"])
                tally[f"getup {row['getup']}"]["ok" if did.get("getup") == g else f"got {did.get('getup')}"] += 1
    for k, c in tally.items():
        print(f"  {k:<16} " + ", ".join(f"{w}: {n}" for w, n in c.most_common()))


if __name__ == "__main__":
    main()
