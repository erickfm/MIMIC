"""Punish practice, server side: a game's conversions (conversions.py) for the page, and the
opponent's options (defender.Defender) for one practice attempt at one of the player's hits or at
one of the opponent's slow moves (practice.openings)."""
import threading

_conv, _press = {}, {}
_lock = threading.Lock()

MOVE_KEYS = ("name", "frame", "last_hit_frame", "script_start", "attacker_free", "damage", "victim_pct", "di", "dx",
             "next_true", "next_gap", "floor", "floor_frame", "floor_dir", "floor_side", "getup", "getup_dir", "getup_side")
CONV_KEYS = ("by", "start_frame", "end_frame", "opening", "opener", "damage", "did_kill", "n_moves", "laser_only",
             "start_pct", "end_pct", "ended", "ending")
OLD_SIM = "Punish practice needs a newer simulator build: run tools/build_native_sim.sh."


def punishes(game, me_port):
    """The game's conversions, each with its moves and how it ended: dict(conversions=[...]) or
    dict(error=...)."""
    from conversions import game_conversions
    key = (game["id"], me_port)
    with _lock:
        if key in _conv:
            return _conv[key]
    extra = {}

    def more(g, me):
        import practice
        extra["openings"] = practice.openings(g, me) if me is not None else []
    r = game_conversions(game["path"], port=me_port, extra=more)
    if "skip" in r:
        out = dict(error=f"This game's punishes can't be listed ({r['skip']}).")
    else:
        from conversions import STAGES
        edge = next((e for name, e in STAGES.values() if name == r["stage"]), None)
        out = dict(edge=edge, openings=extra.get("openings", []),
                   conversions=[dict({k: c.get(k) for k in CONV_KEYS},
                                     moves=[{k: m[k] for k in MOVE_KEYS if k in m} for m in c["moves"]])
                                for c in r["conversions"]])
    with _lock:
        _conv[key] = out
        while len(_conv) > 64:
            _conv.pop(next(iter(_conv)))
    return out


def spec(game, me_port, vic_port, start, di="recorded", tech="mix", getup="mix", air=None, weights=None):
    """The `defend` argument of live.LiveSession / Brancher.run and the frame the player takes over
    at, for practice at the situation whose frame is `start` (one of the player's hits: its
    script_start; or one of the opponent's slow moves: its first frame): (defend, moment).
    weights: practice.Index.weights(opponent's character), for the "real" options.
    Raises ValueError with a sentence for the page."""
    import defender as D
    from rlvr.sim.melee_sim import has_tech_option
    getup = getup or "mix"
    if di not in D.DI or tech not in D.TECH or getup not in D.GETUP or air not in (None,) + D.AIR:
        raise ValueError("Unknown practice option.")
    if not has_tech_option():
        raise ValueError(OLD_SIM)
    r = punishes(game, me_port)
    if "error" in r:
        raise ValueError(r["error"])
    move = next((m for c in r["conversions"] if c["by"] == "me" for m in c["moves"] if m["script_start"] == start), None)
    if move is not None:
        kind = "techchase" if move.get("floor") in ("missed tech", "tech in place", "tech roll") else "followup"
        free = move.get("attacker_free")
        first = [round(127 * v) for v in move.get("di", (0, 0))]
        name, pct = move["name"], move.get("victim_pct")
    else:
        o = next((o for o in r.get("openings", ()) if o["start"] == start), None)
        if o is None:
            raise ValueError("That isn't one of your hits in this game.")
        kind, free, first, name, pct = "missed", o["free_at"], None, o["move"], o["pct"]
    moment = max(start, free - 1) if free is not None else start
    return dict(start=start, di=di, tech=tech, getup=getup, air=air or ("fall" if kind == "techchase" else "bot"),
                first_di=first, weights=weights, edge=r.get("edge"), move=name, kind=kind, pct=pct), moment
