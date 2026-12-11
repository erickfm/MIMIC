#!/usr/bin/env python3
"""What the master does in the player's floor situations: for sampled hits by the player after
which the opponent hit the floor, replay the situation with the opponent taking the DI and floor
option they really took (defender.py) and let the master play the player's side K times. Compares
with what the player did in the real game over the same frames.

  python3 drill/punish_study.py data/drill_punish/conv.jsonl --n 40 --k 8 --out data/drill_punish/master.jsonl

One row per situation: the player's outcome (punished / late / none, damage in the window) and per
try the frame of the master's first hit, the damage and whether a stock was taken.
"""
import argparse, json, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "tools")]


def recorded_option(m):
    """The floor option the opponent really took after this hit, as punish.spec's (tech, getup)."""
    fl = m.get("floor")
    if fl == "tech in place":
        return "in place", None
    if fl == "tech roll" and m.get("floor_side"):
        return m["floor_side"], None
    if fl == "missed tech":
        g = m.get("getup")
        if g == "get up":
            return "miss", "stand"
        if g == "getup attack":
            return "miss", "attack"
        if g == "getup roll" and m.get("getup_side"):
            return "miss", m["getup_side"]
        return "miss", None
    return None, None


def situations(jsonl, outcomes=("none", "late", "punished")):
    from punish_stats import floor_events, floor_option
    G = [json.loads(line) for line in open(jsonl)]
    for g, c, m, out in floor_events(G, "me"):
        if g.get("ics") or out not in outcomes or m["name"] == "laser":
            continue
        tech, getup = recorded_option(m)
        if tech is None:
            continue
        yield dict(path=g["path"], me=g["players"][g["me"]], opp=g["players"][1 - g["me"]], start=m["script_start"],
                   move=m["name"], pct=m["victim_pct"], option=floor_option(m), tech=tech, getup=getup, player=out,
                   hit=m["last_hit_frame"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=180)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import numpy as np
    import torch
    torch.set_num_threads(4)
    import conversions as C
    import punish
    import serve
    from branch import Brancher

    sits = list(situations(a.jsonl))
    random.Random(a.seed).shuffle(sits)
    br = Brancher(a.device)
    done, t0 = 0, time.time()
    with open(a.out, "w") as fh:
        for s in sits:
            if done >= a.n:
                break
            g = dict(id=Path(s["path"]).name, path=s["path"])
            mp, op = s["me"]["port"], s["opp"]["port"]
            row = dict(s, me=s["me"]["char"], opp=s["opp"]["char"])
            try:
                defend, moment = punish.spec(g, mp, op, s["start"], "recorded", s["tech"], s["getup"])
                pol = {mp: serve.policy_dir(s["me"]["char"]), op: serve.policy_dir(s["opp"]["char"])}
                r = br.run(s["path"], moment, a.k, a.horizon, pol, defend=(op, defend))
            except Exception as e:           # an option the sim refuses here, a game the sim can't replay
                row["skip"] = f"{type(e).__name__}: {str(e)[:120]}"
                fh.write(json.dumps(row) + "\n")
                continue
            tries = []
            for ro in r["rollouts"]:
                pct = [f[op][5] for f in ro["frames"]]
                stk = [f[op][6] for f in ro["frames"]]
                hit = next((i + 1 for i, (x, y) in enumerate(zip(pct, pct[1:])) if y > x), None)
                tries.append(dict(first_hit=hit, dealt=round(float(sum(max(0.0, y - x) for x, y in zip(pct, pct[1:]))), 1),
                                  taken=ro["outcome"][mp]["damage_taken"], stock=bool(min(stk) < stk[0]),
                                  lost_stock=bool(ro["outcome"][mp]["stocks_lost"])))
            # the player's real game over the same frames
            game = C.load(s["path"])
            V = next(p for p in game["players"] if p.port == op)
            i0 = int(np.searchsorted(game["frames"], moment))
            seg = V.pct[i0:i0 + a.horizon + 1]
            d = np.diff(seg)
            you_hit = np.flatnonzero(d > 0)
            row.update(moment=moment, tries=tries,
                       you=dict(first_hit=int(you_hit[0]) + 1 if len(you_hit) else None,
                                dealt=round(float(np.clip(d, 0, None).sum()), 1),
                                stock=bool((np.diff(V.stocks[i0:i0 + a.horizon + 1]) < 0).any())))
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            done += 1
            print(f"[{done}/{a.n}] {Path(s['path']).name} {s['move']} {s['pct']:.0f}% {s['option']}: master hit "
                  f"{sum(t['first_hit'] is not None for t in tries)}/{len(tries)}, you {row['you']['first_hit']} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
