#!/usr/bin/env python3
"""A scripted defender for punish practice: after one hit from a recorded game, the player who was
hit holds a chosen DI and takes a chosen option on the floor (tech in place / left / right, or no
tech and then a chosen getup).

The tech has to be pressed in the 20 frames before landing, so the landing frame has to be known.
It is found by running the sim once with the DI and no tech (`probe`): the path to the first landing
depends only on the hit and the DI unless the attacker hits again first.

  python3 drill/defender.py GAME.slp --port 1 --frame 4095               # every option at one hit
  python3 drill/defender.py --study data/drill_punish/conv.jsonl --n 30   # how often each option comes out

Frames: the sim returns frame f's state after the pads sent for f. A script decides the pad for
f + 1 from the state at f.
"""
import argparse, json, os, struct, sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "tools")]

DAMAGE = range(75, 92)
THROWN = range(239, 244)
BOUND, WAIT = (183, 191), (184, 192)
TECHS = {199: "in place", 200: "roll", 201: "roll"}
GETUPS = {186: "stand", 194: "stand", 187: "attack", 195: "attack", 188: "roll", 189: "roll", 196: "roll", 197: "roll"}
FLOOR = set(BOUND) | set(TECHS)
STICK = {"none": (0, 0), "left": (-127, 0), "right": (127, 0), "up": (0, 127), "down": (0, -127)}
DI_OPTIONS = ("none", "left", "right")
TECH_OPTIONS = ("in place", "left", "right", "miss")
GETUP_OPTIONS = ("stand", "left", "right", "attack")
L_BUTTON, A_BUTTON = 0x0040, 0x0100


@dataclass
class View:
    """The fields of one post-frame payload the script reads (offsets = Slippi spec - 1)."""
    state: int
    x: float
    y: float
    pct: float
    stocks: int
    hitstun: bool
    airborne: bool
    hitlag: float

    @classmethod
    def of(cls, p):
        return cls(struct.unpack_from(">H", p, 7)[0], *struct.unpack_from(">ff", p, 9),
                   struct.unpack_from(">f", p, 0x15)[0], p[0x20], bool(p[0x28] & 0x02), bool(p[0x2E]),
                   struct.unpack_from(">f", p, 0x48)[0] if len(p) >= 0x4C else 0.0)


def script_start(post, vic, hit):
    """The last frame that plays as recorded. A hit: the hit's frame. A throw: the frame before the
    victim is thrown (the DI is read at release, so it has to be held through the throw)."""
    f = hit
    while (f - 1, vic, 0) in post and View.of(post[(f - 1, vic, 0)]).state in THROWN:
        f -= 1
    if (f, vic, 0) in post and View.of(post[(f, vic, 0)]).state in THROWN:
        return f - 1
    return hit


class Script:
    """The defender's pads after `start`: the DI stick until the hit's hitlag (or the throw) is over,
    then the tech's direction held until the floor (held, because a fresh flick in tumble ends the
    tumble and there is no tech situation), the tech press on `press_at`'s pad, and after a missed
    tech the getup. A probe is the same script without the press: it gives the landing frame."""

    def __init__(self, Pad, di="none", tech="miss", getup=None, press_at=None, land=None, di_only=False):
        self.Pad, self.di, self.tech, self.getup, self.press_at = Pad, di, tech, getup, press_at
        self.di_only = di_only    # only the DI is scripted: over as soon as it has been read
        self.land = land          # the landing frame a probe found: its pad carries the tech's direction
        self.launched = False     # the DI has been read
        self.floored = False
        self.done = False         # the option is over (or can't go on): someone else plays from here
        self.why = None

    def _over(self, v):
        if v.state <= 10:
            return "died"
        if self.floored:
            if v.state in WAIT and not self.getup:
                return "lying: the getup is not scripted"
            if v.state not in range(183, 205):
                return "up"
            return None
        if self.launched:
            if self.di_only:
                return "launched"
            if v.hitlag > 0:
                return "hit again"
            if v.state not in DAMAGE and v.state not in THROWN and not v.hitstun:
                return "no floor"
        return None

    def pad(self, f, v):
        """The pad for frame f + 1, given the defender's state at f. Sets `done` when that pad is
        the script's last word (it is neutral then)."""
        p = self.Pad()
        if v.state in FLOOR:
            self.floored = True
        self.why = self.why or self._over(v)
        if self.why:
            self.done = True
            return p
        if not self.launched:
            p.stick_x, p.stick_y = STICK[self.di] if isinstance(self.di, str) else self.di     # (or raw x, y)
            if v.state in DAMAGE and v.hitlag <= 1.0:
                self.launched = True                  # f + 1 is past the hitlag: the DI was read
        elif not self.floored and self.tech in ("left", "right"):
            p.stick_x = STICK[self.tech][0]
        if self.land is not None and f + 1 == self.land and self.tech != "miss":
            # a hit that floors them as its hitlag ends: the landing frame's stick is the tech's
            p.stick_x, p.stick_y = STICK[self.tech] if self.tech in STICK else (0, 0)
        if self.press_at is not None and f + 1 == self.press_at:
            p.button |= L_BUTTON
            p.trigger_l = 255
        if v.state in WAIT and self.getup:
            if self.getup == "stand":
                p.stick_y = 127
            elif self.getup == "attack":
                p.button |= A_BUTTON
            else:
                p.stick_x = STICK[self.getup][0]
        return p


def locked_out(pre, vic, start, land):
    """The frame of the latest recorded shield press in the second before landing, or None: the
    likely reason when no tech comes out (the count of frames since a press stops during hitlag, so
    the 40 can be more than 40 frames of the clock)."""
    def held(f):
        p = pre.get((f, vic, 0))
        if p is None:
            return (False,) * 4
        b = struct.unpack_from(">H", p, 48)[0]
        l, r = struct.unpack_from(">ff", p, 50)
        return (bool(b & 0x0040), bool(b & 0x0020), l > 0.3, r > 0.3)
    for f in range(start, land - 62, -1):
        if any(now and not was for now, was in zip(held(f), held(f - 1))):
            return f
    return None


def play(slp, vic, start, script, limit=220, after_floor=45, rec=None, others_until=None):
    """Replay `slp` through `start`, then the defender follows `script`; everyone else plays as
    recorded through `others_until` (default `start`) and holds nothing after it. Returns the
    defender's View per frame from `start` on: {frame: View}."""
    from pads import pad_from_pre
    from rlvr.sim.melee_sim import Pad
    from seeds import Seeds, open_sim
    from tools.sim_env_check import recorded
    pre, _ = rec or recorded(slp)
    sim, seed_of = open_sim(slp, Seeds.of(slp))
    pads = lambda f: [pad_from_pre(pre[(f, q, 0)]) if (f, q, 0) in pre else Pad() for q in range(4)]
    out, floor_at = {}, None
    try:
        fr = sim.reset(initial_pads=pads(-123), seed=seed_of(-123))
        seen = None
        while fr is not None and fr.index < start:
            seen = fr.index
            fr = sim.step(pads(fr.index + 1), seed_of(fr.index + 1))
        if fr is None:
            raise RuntimeError(f"the sim's game ended at frame {seen}, before frame {start}")
        while fr is not None and fr.index < start + limit:
            v = View.of(fr.post[(vic, 0)])
            out[fr.index] = v
            if floor_at is None and v.state in FLOOR:
                floor_at = fr.index
            if floor_at is not None and fr.index >= floor_at + after_floor and not script.getup:
                break
            if floor_at is not None and script.getup and fr.index >= floor_at + after_floor + 60:
                break
            wire = pads(fr.index + 1) if others_until is not None and fr.index + 1 <= others_until else [Pad(), Pad(), Pad(), Pad()]
            wire[vic] = script.pad(fr.index, v)
            fr = sim.step(wire, seed_of(fr.index + 1))
    finally:
        sim.close()
    return out


def outcome(views, start):
    """What the defender did on the floor: dict(floor=frame or None, what=..., x=..., getup=...)."""
    fs = sorted(views)
    stocks0 = views[fs[0]].stocks
    for f in fs:
        v = views[f]
        if v.stocks < stocks0 or v.state <= 10:
            return dict(floor=None, what="died", frame=f)
        if v.state in FLOOR:
            later = [views[g] for g in fs if f <= g <= f + 30]
            dx = later[-1].x - v.x
            if v.state in TECHS:
                what = TECHS[v.state]
                if what == "roll":
                    what = "right" if dx > 0 else "left"
                return dict(floor=f, what=what, x=round(v.x, 1), y=round(v.y, 1), end_x=round(later[-1].x, 1))
            res = dict(floor=f, what="miss", x=round(v.x, 1), y=round(v.y, 1))
            for g in fs:
                if g > f and views[g].state in GETUPS:
                    w = GETUPS[views[g].state]
                    if w == "roll":
                        end = [views[h] for h in fs if g <= h <= g + 25][-1]
                        w = "right" if end.x > views[g].x else "left"
                    res["getup"], res["getup_frame"] = w, g
                    break
                if g > f and views[g].state not in range(183, 199):
                    res["getup"] = "left the floor"       # slid off, or was hit
                    break
            return res
        if f > start + 1 and v.state not in DAMAGE and v.state not in THROWN and v.hitlag <= 0 and not v.hitstun:
            return dict(floor=None, what="no floor", frame=f, state=v.state, x=round(v.x, 1), y=round(v.y, 1))
    return dict(floor=None, what="still in the air", frame=fs[-1])


def find_press(slp, vic, start, di="none", tech="in place", others_until=None, rec=None):
    """Where the tech press goes for one option: dict(ok, press_at, land, why, got). ok is False
    when the option can't happen at this hit (why: 'no floor', 'died', 'locked out', 'failed').
    tech 'miss' needs no press: ok says whether they hit the floor at all with this DI."""
    from rlvr.sim.melee_sim import Pad
    from tools.sim_env_check import recorded
    rec = rec or recorded(slp)
    kw = dict(rec=rec, others_until=others_until)
    probe = outcome(play(slp, vic, start, Script(Pad, di=di, tech=tech), **kw), start)
    if probe["floor"] is not None and probe["what"] != "miss":
        # they tech without a press from the script: a shield press in the recorded game, shortly
        # before the hit, is still good at landing. Only the direction is the script's.
        if tech != "miss":
            got = outcome(play(slp, vic, start, Script(Pad, di=di, tech=tech, land=probe["floor"]), **kw), start)
            if got["what"] == tech:
                return dict(ok=True, press_at=None, land=probe["floor"], why=None, got=got)
            probe = got
        return dict(ok=False, press_at=None, land=probe["floor"], why="already teching", got=probe)
    if probe["what"] != "miss":
        return dict(ok=False, press_at=None, land=None, why=probe["what"], got=probe)
    land = probe["floor"]
    if tech == "miss":
        return dict(ok=True, press_at=None, land=land, why=None, got=probe)
    # The game takes the tech when the last shield press is under 20 frames old at landing and came
    # 40 or more frames after the press before it (ftCo_800986B0); a press made in the recorded game
    # before the hit counts as that earlier press. The sim is the judge: try a few times.
    got = probe
    for back in (3, 1, 8, 15):
        press = land - back
        if press <= start:
            continue
        got = outcome(play(slp, vic, start, Script(Pad, di=di, tech=tech, press_at=press, land=land), **kw), start)
        if got["what"] == tech:
            return dict(ok=True, press_at=press, land=land, why=None, got=got)
    lock = locked_out(rec[0], vic, start, land)
    return dict(ok=False, press_at=None, land=land, why="locked out" if lock is not None else "failed", got=got)


def options_at(slp, vic, hit, dis=DI_OPTIONS, techs=("in place", "left", "right"), getups=GETUP_OPTIONS, getup_di="none"):
    """Every option at one hit (`hit`: the last frame that plays as recorded, conversions.py's
    script_start): [{di, tech, getup, got: outcome, ok, why}]. `why` says when an option
    can't happen here: 'no floor' (with this DI they never land in tumble), 'locked out' (a recorded
    shield press shortly before the hit), 'slid off' (no getup: they bounce off the edge)."""
    from rlvr.sim.melee_sim import Pad
    from tools.sim_env_check import recorded
    rec = recorded(slp)
    start = hit
    rows = []
    for di in dis:
        miss = find_press(slp, vic, start, di, "miss", rec=rec)
        rows.append(dict(di=di, tech="miss", getup=None, got=miss["got"], ok=miss["ok"], why=miss["why"], start=start))
        for tech in techs:
            r = find_press(slp, vic, start, di, tech, rec=rec)
            rows.append(dict(di=di, tech=tech, getup=None, got=r["got"], ok=r["ok"], why=r["why"], land=r["land"],
                             press=None if r["press_at"] is None else r["land"] - r["press_at"]))
        if di == getup_di and miss["ok"]:
            for gu in getups:
                got = outcome(play(slp, vic, start, Script(Pad, di=di, getup=gu), rec=rec), start)
                ok = got.get("getup") == gu
                rows.append(dict(di=di, tech="miss", getup=gu, got=got, ok=ok,
                                 why=None if ok else ("slid off" if got.get("getup") == "left the floor" else "failed")))
    return rows


def _study_one(args):
    slp, vic, hit, tag = args
    try:
        return dict(tag=tag, rows=options_at(slp, vic, hit))
    except Exception as e:
        return dict(tag=tag, error=f"{type(e).__name__}: {str(e)[:160]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slp", nargs="?")
    ap.add_argument("--port", type=int, help="the player who was hit (0-3)")
    ap.add_argument("--frame", type=int, help="the last frame that plays as recorded (a hit's script_start)")
    ap.add_argument("--study", help="conv.jsonl: sample floor situations from it")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.slp:
        for r in options_at(a.slp, a.port, a.frame):
            print(json.dumps(r))
        return
    import random
    from concurrent.futures import ProcessPoolExecutor
    ev = []
    for line in open(a.study):
        g = json.loads(line)
        if g.get("ics"):
            continue                                    # the sim doesn't play Ice Climbers games
        vic = g["players"][1 - g["me"]]["port"]
        for c in g["conversions"]:
            if c["by"] != "me":
                continue
            for m in c["moves"]:
                if "floor" in m and m["floor"] in ("missed tech", "tech in place", "tech roll"):
                    ev.append((g["path"], vic, m["script_start"], f"{Path(g['path']).name}:{m['script_start']}:{m['name']}:{m['victim_pct']:.0f}%"))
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
    import collections
    tally = collections.defaultdict(collections.Counter)
    for r in res:
        for row in r.get("rows", ()):
            key = ("no tech" if row["tech"] == "miss" and row["getup"] is None
                   else f"tech {row['tech']}" if row["getup"] is None else f"getup {row['getup']}")
            tally[key]["ok" if row["ok"] else row["why"]] += 1
    for k, c in tally.items():
        print(f"  {k:<16} " + ", ".join(f"{w}: {n}" for w, n in c.most_common()))


if __name__ == "__main__":
    main()
