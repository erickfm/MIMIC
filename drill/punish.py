"""Punish practice, server side: a game's conversions (conversions.py) for the page, and the
defender script (defender.py) for one practice attempt at one of the player's hits."""
import threading

_conv, _press = {}, {}
_lock = threading.Lock()

DI = ("recorded", "none", "left", "right", "up", "down", "in", "away")
TECH = ("bot", "in place", "left", "right", "in", "away", "miss")
GETUP = (None, "bot", "stand", "left", "right", "in", "away", "attack")
MOVE_KEYS = ("name", "frame", "last_hit_frame", "script_start", "attacker_free", "damage", "victim_pct", "di", "dx",
             "next_true", "next_gap", "floor", "floor_frame", "floor_dir", "floor_side", "getup", "getup_dir", "getup_side")
CONV_KEYS = ("by", "start_frame", "end_frame", "opening", "opener", "damage", "did_kill", "n_moves", "laser_only",
             "start_pct", "end_pct", "ended", "ending")
WHY = {
    "no floor": "With that DI they don't land on the floor in tumble here, so there is no tech to choose.",
    "died": "With that DI the hit kills them.",
    "still in the air": "With that DI they are still in the air four seconds later.",
    "locked out": "They can't tech here: they had pressed shield shortly before the hit, and the game ignores a tech that soon after.",
    "already teching": "They tech here whatever is chosen: a shield press from just before the hit is still good at landing.",
    "failed": "That option didn't come out in the simulator at this hit.",
}


def punishes(game, me_port):
    """The game's conversions, each with its moves and how it ended: dict(conversions=[...]) or
    dict(error=...)."""
    from conversions import game_conversions
    key = (game["id"], me_port)
    with _lock:
        if key in _conv:
            return _conv[key]
    r = game_conversions(game["path"], port=me_port)
    if "skip" in r:
        out = dict(error=f"This game's punishes can't be listed ({r['skip']}).")
    else:
        out = dict(conversions=[dict({k: c.get(k) for k in CONV_KEYS},
                                     moves=[{k: m[k] for k in MOVE_KEYS if k in m} for m in c["moves"]])
                                for c in r["conversions"]])
    with _lock:
        _conv[key] = out
        while len(_conv) > 64:
            _conv.pop(next(iter(_conv)))
    return out


def _side(word, dx):
    """in / away, relative to the attacker when the hit landed, as left / right."""
    if word == "away":
        return "right" if dx > 0 else "left"
    if word == "in":
        return "left" if dx > 0 else "right"
    return word


def spec(game, me_port, vic_port, start, di="recorded", tech="bot", getup=None):
    """The `defend` argument of live.LiveSession and the frame the player takes over at, for a
    practice attempt at the player's hit whose script_start is `start`: (defend, moment).
    Raises ValueError with a sentence for the page when the option can't happen at this hit."""
    from defender import find_press
    if di not in DI or tech not in TECH or getup not in GETUP:
        raise ValueError("Unknown practice option.")
    r = punishes(game, me_port)
    if "error" in r:
        raise ValueError(r["error"])
    move = next((m for c in r["conversions"] if c["by"] == "me" for m in c["moves"] if m["script_start"] == start), None)
    if move is None:
        raise ValueError("That isn't one of your hits in this game.")
    dx = move.get("dx") or 1.0
    di_w = [round(127 * v) for v in move.get("di", (0, 0))] if di == "recorded" else _side(di, dx)
    tech_w = _side(tech, dx)
    getup_w = None if getup in (None, "bot") else _side(getup, dx)
    free = move.get("attacker_free")
    moment = max(start, free - 1) if free is not None else start
    defend = dict(start=start, di=di_w, di_name=di, tech_name=tech, getup_name=getup, move=move["name"])
    if tech == "bot":
        return dict(defend, tech="miss", getup=None, press_at=None, land=None, di_only=True), moment
    key = (game["id"], vic_port, start, str(di_w), tech_w, moment)
    with _lock:
        got = _press.get(key)
    if got is None:
        got = find_press(game["path"], vic_port, start, di_w, tech_w, others_until=moment)
        with _lock:
            _press[key] = got
            while len(_press) > 512:
                _press.pop(next(iter(_press)))
    if not got["ok"]:
        raise ValueError(WHY.get(got["why"], WHY["failed"]))
    return dict(defend, tech=tech_w, getup=getup_w if tech_w == "miss" else None, press_at=got["press_at"],
                land=got["land"], di_only=False), moment
