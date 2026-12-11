#!/usr/bin/env python3
"""Summaries of drill/conversions.py's output (one JSON line per game): sanity checks, how
conversions end, and the list of dropped-punish candidates.

  python3 drill/punish_stats.py data/drill_punish/conv.jsonl                 # tables
  python3 drill/punish_stats.py data/drill_punish/conv.jsonl --examples 5    # + examples per ending
  python3 drill/punish_stats.py data/drill_punish/conv.jsonl --candidates data/drill_punish/dropped.jsonl

A dropped-punish candidate (this file's definition, not Slippi's): a conversion by the player that
was not a trade, did not kill, was not lasers only, and ended with the player free at least
`--min-adv` frames before the opponent while within `--max-dist` of them.
"""
import argparse, collections, json, statistics
from pathlib import Path

DROP_LABELS = ("tech chase missed", "whiff", "no attempt", "shielded", "edgeguard survived", "reversal")


def games(path):
    with open(path) as fh:
        for line in fh:
            yield json.loads(line)


def is_candidate(c, min_adv, max_dist):
    e = c["ending"]
    return (c["by"] == "me" and c["opening"] != "trade" and not c["did_kill"] and not c["laser_only"]
            and c["n_moves"] >= 1 and c["ended"] in DROP_LABELS
            and e["advantage"] is not None and e["advantage"] >= min_adv and e["distance"] <= max_dist)


def table(title, rows, cols):
    print(f"\n{title}")
    w = [max(len(str(r[i])) for r in [cols] + rows) for i in range(len(cols))]
    for r in [cols] + rows:
        print("  " + "  ".join(str(x).ljust(w[i]) if i == 0 else str(x).rjust(w[i]) for i, x in enumerate(r)))


def floor_option(m):
    """The opponent's choice on the floor after this hit, as one label (None: never hit the floor)."""
    fl = m.get("floor")
    if fl is None:
        return None
    if fl == "tech roll":
        return f"tech {m.get('floor_dir') or 'roll'}"
    if fl == "missed tech":
        g = m.get("getup")
        if g == "getup roll":
            return f"missed, roll {m.get('getup_dir') or '?'}"
        return f"missed, {g}" if g else "missed, hit before getup"
    return fl


def floor_events(G, by):
    """One row per floor event after a hit by `by`: (game, conversion, move, outcome).
    outcome: 'punished' (next hit lands before they are up and able to act), 'late' (next hit of the
    same conversion lands after that), 'none'."""
    for g in G:
        for c in g["conversions"]:
            if c["by"] != by:
                continue
            mv = c["moves"]
            for k, m in enumerate(mv):
                if "floor" not in m:
                    continue
                if k + 1 < len(mv):
                    nf, fe = mv[k + 1]["frame"], m.get("floor_end")
                    out = "punished" if fe is None or nf <= fe else "late"
                else:
                    out = "none"
                yield g, c, m, out


def di_bucket(m):
    """The stick the opponent held coming out of hitlag, relative to the attacker."""
    if "di" not in m:
        return None
    x, y = m["di"]
    if abs(x) >= 0.2875:
        return "away" if x * m["dx"] > 0 else "in"
    if y <= -0.2875:
        return "down"
    if y >= 0.2875:
        return "up"
    return "none"


def pct_bucket(p):
    return "0-29" if p < 30 else "30-59" if p < 60 else "60-99" if p < 100 else "100+"


def tech_tables(G):
    for by, name in (("me", "the player hits, the opponent is on the floor"), ("opp", "opponents hit, the player is on the floor")):
        ev = list(floor_events(G, by))
        cnt = collections.Counter(floor_option(m) for _, _, m, _ in ev)
        rows = []
        for opt, k in cnt.most_common():
            sub = [o for _, _, m, o in ev if floor_option(m) == opt]
            rows.append([opt, k, f"{100 * k / len(ev):.1f}%"] + [f"{100 * sub.count(x) / k:.0f}%" for x in ("punished", "late", "none")])
        tot = [o for _, _, _, o in ev]
        rows.append(["all", len(ev), "100%"] + [f"{100 * tot.count(x) / len(ev):.0f}%" for x in ("punished", "late", "none")])
        table(f"Floor situations: {name} ({len(ev)})", rows, ["their choice", "count", "share", "punished", "hit late", "not hit"])
    ev = list(floor_events(G, "me"))
    by_char = collections.defaultdict(list)
    for g, _, m, o in ev:
        by_char[g["players"][1 - g["me"]]["char"]].append((floor_option(m), o))
    rows = []
    for ch, sub in sorted(by_char.items(), key=lambda t: -len(t[1]))[:8]:
        opts = collections.Counter(o for o, _ in sub)
        tech = sum(k for o, k in opts.items() if not o.startswith("missed"))
        rows.append([ch, len(sub), f"{100 * tech / len(sub):.0f}%",
                     f"{100 * opts['tech in place'] / len(sub):.0f}%", f"{100 * opts['tech away'] / len(sub):.0f}%", f"{100 * opts['tech in'] / len(sub):.0f}%",
                     f"{100 * sum(o == 'punished' for _, o in sub) / len(sub):.0f}%"])
    table("The player's floor situations by opponent character", rows,
          ["opponent", "count", "teched", "in place", "away", "in", "punished"])
    # where was the player when they hit the floor?
    rows = []
    for lab, test in (("free and within 30", lambda m: m["floor_att_free"] and m["floor_dist"] <= 30),
                      ("free, 30 to 60 away", lambda m: m["floor_att_free"] and 30 < m["floor_dist"] <= 60),
                      ("free, further", lambda m: m["floor_att_free"] and m["floor_dist"] > 60),
                      ("still in a move", lambda m: not m["floor_att_free"])):
        sub = [o for _, _, m, o in ev if test(m)]
        if sub:
            rows.append([lab, len(sub)] + [f"{100 * sub.count(x) / len(sub):.0f}%" for x in ("punished", "late", "none")])
    table("The player's floor situations by where the player was when they hit the floor", rows,
          ["player", "count", "punished", "hit late", "not hit"])


def followup_tables(G, top=8):
    """After a hit that did not put them on the floor: did the next hit land before they could act?"""
    rows_by = collections.defaultdict(list)
    for g in G:
        for c in g["conversions"]:
            if c["by"] != "me" or c["laser_only"]:
                continue
            mv = c["moves"]
            for k, m in enumerate(mv):
                if "floor" in m or m["name"] == "laser":
                    continue
                last = k + 1 == len(mv)
                if last and c["did_kill"]:
                    continue                                    # the hit that killed
                out = "none" if last else ("true" if m.get("next_true") else "late")
                rows_by[m["name"]].append((pct_bucket(m["victim_pct"]), di_bucket(m), out, g["players"][1 - g["me"]]["char"]))
    names = sorted(rows_by, key=lambda k: -len(rows_by[k]))[:top]
    rows = []
    for nm in names:
        sub = rows_by[nm]
        rows.append([nm, len(sub)] + [f"{100 * sum(o == x for _, _, o, _ in sub) / len(sub):.0f}%" for x in ("true", "late", "none")])
    table("After the player's hit (no floor): the next hit", rows, ["move", "count", "before they could act", "after", "no next hit"])
    for nm in names[:4]:
        sub = rows_by[nm]
        rows = []
        for pb in ("0-29", "30-59", "60-99", "100+"):
            for db in ("none", "in", "away", "down", "up"):
                ss = [o for p_, d_, o, _ in sub if p_ == pb and d_ == db]
                if len(ss) >= 30:
                    rows.append([pb, db, len(ss)] + [f"{100 * ss.count(x) / len(ss):.0f}%" for x in ("true", "late", "none")])
        table(f"{nm}: by their percent and stick", rows, ["percent", "stick", "count", "before they could act", "after", "no next hit"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl")
    ap.add_argument("--min-adv", type=int, default=10)
    ap.add_argument("--max-dist", type=float, default=60.0)
    ap.add_argument("--examples", type=int, default=0)
    ap.add_argument("--candidates", help="write the candidates here, one JSON line each")
    ap.add_argument("--tables", choices=["all", "tech", "followup"], help="only the floor / follow-up tables")
    a = ap.parse_args()

    G = list(games(a.jsonl))
    if a.tables:
        if a.tables in ("all", "tech"):
            tech_tables(G)
        if a.tables in ("all", "followup"):
            followup_tables(G)
        return
    n_games = len(G)
    convs = [(g, c) for g in G for c in g["conversions"]]
    mine = [(g, c) for g, c in convs if c["by"] == "me"]
    theirs = [(g, c) for g, c in convs if c["by"] == "opp"]
    print(f"{n_games} games, {len(convs)} conversions ({len(mine)} by the player, {len(theirs)} by opponents), "
          f"{len(convs) / max(1, n_games):.1f} per game")

    # ── sanity: do conversions account for the damage and the stocks? ──
    cov, kills_ok, kills_all = [], 0, 0
    for g in G:
        for who, vic in ((g["me"], 1 - g["me"]), (1 - g["me"], g["me"])):
            by = "me" if who == g["me"] else "opp"
            cs = [c for c in g["conversions"] if c["by"] == by]
            taken = g["players"][vic]["damage_taken"]
            if taken > 0:
                cov.append(sum(c["damage"] for c in cs) / taken)
            kills_all += g["players"][vic]["stocks_lost"]
            kills_ok += sum(c["did_kill"] for c in cs)
    cov.sort()
    print(f"check: conversions hold {100 * statistics.mean(cov):.1f}% of all damage taken (median {100 * cov[len(cov) // 2]:.1f}%, "
          f"5th percentile {100 * cov[len(cov) // 20]:.1f}%); {kills_ok} of {kills_all} stocks lost end a conversion "
          f"({100 * kills_ok / max(1, kills_all):.1f}%; the rest are self-destructs or deaths with no hit)")

    def summary(cs, name):
        real = [c for _, c in cs if not c["laser_only"]]
        k = sum(c["did_kill"] for c in real)
        return [name, len(cs), len(real), f"{statistics.mean(c['damage'] for c in real):.1f}",
                f"{statistics.mean(c['n_moves'] for c in real):.2f}", f"{len(real) / max(1, k):.1f}",
                f"{100 * sum(c['n_moves'] >= 2 for c in real) / len(real):.0f}%",
                f"{100 * sum(c['opening'] == 'neutral-win' for c in real) / len(real):.0f}%"]
    table("Per side (laser-only conversions left out of everything but the first count)",
          [summary(mine, "player"), summary(theirs, "opponents")],
          ["", "conversions", "without lasers", "damage each", "moves each", "openings per kill", "2+ moves", "neutral wins"])

    # ── how conversions end ──
    for cs, name in ((mine, "the player's"), (theirs, "opponents'")):
        real = [c for _, c in cs if not c["laser_only"] and c["opening"] != "trade"]
        cnt = collections.Counter(c["ended"] for c in real)
        rows = []
        for lab, k in cnt.most_common():
            sub = [c for c in real if c["ended"] == lab]
            adv = [c["ending"]["advantage"] for c in sub if c["ending"]["advantage"] is not None]
            rows.append([lab, k, f"{100 * k / len(real):.1f}%", f"{statistics.mean(c['damage'] for c in sub):.1f}",
                         f"{statistics.median(adv):.0f}" if adv else "-",
                         f"{100 * sum(c['ending']['then_hit'] for c in sub) / k:.0f}%"])
        table(f"How {name} conversions end (no trades, no laser-only; {len(real)})", rows,
              ["ended", "count", "share", "damage", "median advantage", "then got hit"])

    # ── openers ──
    real = [c for _, c in mine if c["opening"] != "trade"]
    by_op = collections.defaultdict(list)
    for c in real:
        by_op[c["opener"]].append(c)
    rows = []
    for op, sub in sorted(by_op.items(), key=lambda t: -len(t[1]))[:14]:
        rows.append([op, len(sub), f"{statistics.mean(c['damage'] for c in sub):.1f}",
                     f"{100 * sum(c['n_moves'] >= 2 for c in sub) / len(sub):.0f}%",
                     f"{100 * sum(c['did_kill'] for c in sub) / len(sub):.1f}%",
                     f"{100 * sum(c['n_moves'] == 1 and not c['did_kill'] for c in sub) / len(sub):.0f}%"])
    table("The player's openers", rows, ["opener", "count", "damage", "2+ moves", "kill", "one move, no kill"])

    # ── candidates ──
    cand = [(g, c) for g, c in mine if is_candidate(c, a.min_adv, a.max_dist)]
    base = [c for _, c in mine if c["opening"] != "trade" and not c["laser_only"] and not c["did_kill"]]
    print(f"\nDropped-punish candidates (advantage >= {a.min_adv} frames, distance <= {a.max_dist:.0f}): {len(cand)} "
          f"of {len(base)} non-kill conversions ({100 * len(cand) / max(1, len(base)):.0f}%), {len(cand) / max(1, n_games):.1f} per game")
    rows = []
    for lab in DROP_LABELS:
        sub = [c for _, c in cand if c["ended"] == lab]
        if sub:
            rows.append([lab, len(sub), f"{statistics.median(c['ending']['advantage'] for c in sub):.0f}",
                         f"{statistics.median(c['ending']['distance'] for c in sub):.0f}",
                         f"{statistics.mean(c['ending']['victim_pct'] for c in sub):.0f}%"])
    table("Candidates by ending", rows, ["ended", "count", "median advantage", "median distance", "opponent percent"])
    by_char = collections.Counter(g["players"][1 - g["me"]]["char"] for g, _ in cand)
    games_char = collections.Counter(g["players"][1 - g["me"]]["char"] for g in G)
    table("Candidates by opponent character", [[ch, k, games_char[ch], f"{k / games_char[ch]:.1f}"] for ch, k in by_char.most_common(10)],
          ["opponent", "candidates", "games", "per game"])
    adv_hist = collections.Counter(min(60, 10 * (c["ending"]["advantage"] // 10)) for _, c in cand)
    table("Candidates by advantage", [[f"{k}-{k + 9}" if k < 60 else "60+", adv_hist[k]] for k in sorted(adv_hist)], ["frames", "count"])

    if a.examples:
        import random
        rnd = random.Random(0)
        for lab in DROP_LABELS:
            sub = [(g, c) for g, c in cand if c["ended"] == lab]
            rnd.shuffle(sub)
            print(f"\n{lab}:")
            for g, c in sub[:a.examples]:
                e = c["ending"]
                mv = " > ".join(m["name"] for m in c["moves"])
                print(f"  {Path(g['path']).name}  frame {e['last_hit_frame']}  vs {g['players'][1 - g['me']]['char']}  "
                      f"{e['victim_pct']:.0f}%  {mv}  | free {e['advantage']} frames early, {e['distance']:.0f} away; "
                      f"they: {e['tech'] or e['victim_escape_action']}{' ' + e['getup'] if e['getup'] else ''}"
                      f"{' (' + e['roll_dir'] + ')' if e.get('roll_dir') else ''}; attempts {e['attempts']}")
    if a.candidates:
        with open(a.candidates, "w") as fh:
            for g, c in cand:
                fh.write(json.dumps(dict(path=g["path"], start_at=g["start_at"], stage=g["stage"],
                                         me=g["players"][g["me"]]["char"], opp=g["players"][1 - g["me"]]["char"], **c)) + "\n")
        print(f"\n{len(cand)} candidates written to {a.candidates}")


if __name__ == "__main__":
    main()
