#!/usr/bin/env python3
"""Conversions (punishes) of both players in a .slp, and how each one ended.

A conversion is Slippi's: it starts when a player is put in a damage or grabbed state and ends
when they lose the stock or have been back in control for 45 frames without being hit again.
`slippi_conversions` is a line-for-line port of slippi-js 9.1.3 (stats/conversions, stats/common),
so its output can be checked against the official parser (tools: --check-js). Everything else here
is added on top of that container and is this file's own definition:

  - per move: the frame the victim could act again (`escape`, by decision_points.can_act), whether
    the next hit came before that (a true follow-up) or after it, and the victim's DI stick;
  - at the end: the attacker's frame advantage on the last hit (the victim's escape frame minus the
    attacker's own first can-act frame), how far apart they were, what the victim did to get out,
    what the attacker did, and one label for how it ended (kill, reversal, shielded, tech chase
    missed, edgeguard survived, whiff, no attempt, ...).

Known limits (not handled, flagged in the output where possible):
  - Ice Climbers (only the leader is read), Zelda/Sheik transforms, items, stage hazards.
  - Damage with no damage state (Fox's laser) starts no conversion, as in slippi-js.
  - `can_act` uses Fox's normal-landing lag for every character and misses choices a move allows
    through its own code (see decision_points.py), so escape frames can be a few frames late.
  - The DI stick is the stick on the first frame out of hitlag (slippistats' rule); not validated
    against the game's own DI code.

  python3 drill/conversions.py GAME.slp [--code WAVE#666]            # one game, readable
  python3 drill/conversions.py --dir ~/Slippi --code WAVE#666 --out data/drill_punish/conv.jsonl
"""
import argparse, json, os, sys, unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "drill"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# ── slippi-js stats/common (9.1.3) ─────────────────────────────────────────────────────────────
PUNISH_RESET_FRAMES = 45


def is_damaged(s):
    return (0x4B <= s <= 0x5B) or s == 0x26 or s == 0xB9 or s == 0xC1


def is_grabbed(s):
    return 0xDF <= s <= 0xE8


def is_command_grabbed(s):
    return ((0x10A <= s <= 0x130) or (0x147 <= s <= 0x152)) and s != 0x125


def is_in_control(s):
    # slippi-js: groundAttack is `state > GROUND_ATTACK_START`, so jab 1 (0x2C) is not "in control"
    return (0x0E <= s <= 0x18) or (0x27 <= s <= 0x29) or (0x2C < s <= 0x40) or s == 0xD4


# ── states used by the added fields ────────────────────────────────────────────────────────────
DYING = range(0x00, 0x0B)
TECH = {199: "tech in place", 200: "tech roll", 201: "tech roll", 202: "wall tech", 203: "wall jump tech",
        204: "ceiling tech"}
MISSED_TECH = {183, 191}                       # DOWN_BOUND_U / _D
DOWN = range(183, 199)                         # lying, getups, getup attack, getup rolls
GETUP = {186: "get up", 194: "get up", 187: "getup attack", 195: "getup attack",
         188: "getup roll", 196: "getup roll", 189: "getup roll", 197: "getup roll"}
SHIELD_STUN = 181                              # GUARD_SET_OFF
LEDGE_CATCH = {252, 253}
ATTACK_STATES = set(range(44, 70)) | {212, 214}        # ground attacks, aerials, grab, dash grab
ESCAPE_NAMES = {24: "jump", 25: "jump", 26: "jump", 27: "double jump", 28: "double jump", 236: "air dodge",
                178: "shield", 179: "shield", 182: "powershield", 233: "roll", 234: "roll", 235: "spot dodge",
                212: "grab", 214: "dash grab", 252: "ledge", 253: "ledge", 20: "dash", 21: "run",
                39: "crouch", 40: "crouch"}
MOVE_NAMES = {1: "misc", 2: "jab", 3: "jab", 4: "jab", 5: "rapid jabs", 6: "dash attack", 7: "forward tilt",
              8: "up tilt", 9: "down tilt", 10: "forward smash", 11: "up smash", 12: "down smash", 13: "nair",
              14: "forward air", 15: "back air", 16: "up air", 17: "down air", 18: "neutral B", 19: "side B",
              20: "up B", 21: "down B", 50: "getup attack", 51: "getup attack", 52: "pummel",
              53: "forward throw", 54: "back throw", 55: "up throw", 56: "down throw", 61: "ledge attack",
              62: "ledge attack"}
# external character id -> name (Slippi/peppi CSS order)
CHARS = ["CPTFALCON", "DK", "FOX", "GAMEANDWATCH", "KIRBY", "BOWSER", "LINK", "LUIGI", "MARIO", "MARTH",
         "MEWTWO", "NESS", "PEACH", "PIKACHU", "ICE_CLIMBERS", "JIGGLYPUFF", "SAMUS", "YOSHI", "ZELDA",
         "SHEIK", "FALCO", "YLINK", "DOC", "ROY", "PICHU", "GANONDORF"]
LASER_CHARS = {"FOX", "FALCO"}
SHINE_CHARS = {"FOX", "FALCO"}
STAGES = {2: ("Fountain of Dreams", 63.35), 3: ("Pokemon Stadium", 87.75), 8: ("Yoshi's Story", 56.0),
          28: ("Dream Land", 77.27), 31: ("Battlefield", 68.4), 32: ("Final Destination", 85.57)}


def move_name(char, move_id):
    if move_id == 18 and char in LASER_CHARS:
        return "laser"
    if move_id == 21 and char in SHINE_CHARS:
        return "shine"
    return MOVE_NAMES.get(int(move_id), f"move {int(move_id)}")


def norm_code(c):
    """Connect codes are stored with a full-width '＃'."""
    return unicodedata.normalize("NFKC", c or "").upper()


# ── loading ────────────────────────────────────────────────────────────────────────────────────
class Player:
    pass


def load(path):
    """Both players' per-frame arrays, one row per game frame (rollbacks: the last copy of each
    frame). Returns None for anything that isn't a 1v1 between two human-controlled ports."""
    from peppi_py import read_slippi
    import decision_points as D
    g = read_slippi(str(path))
    ps = g.start.players
    if len(ps) != 2 or g.start.is_teams:
        return None
    ids = np.asarray(g.frames.id, dtype=np.int64)
    last = {}
    for i, f in enumerate(ids.tolist()):
        last[f] = i
    keep = np.fromiter((last[f] for f in sorted(last)), dtype=np.int64, count=len(last))
    frames = ids[keep]
    if len(frames) < 2 or np.any(np.diff(frames) != 1):
        return None                         # a gap in the frame ids: don't guess
    game = dict(path=str(path), frames=frames, stage=int(g.start.stage), version=tuple(g.start.slippi.version),
                start_at=(g.metadata or {}).get("startAt"), end=None, players=[], ics=False)
    if g.end is not None:
        game["end"] = dict(method=int(g.end.method), lras=(int(g.end.lras_initiator) if g.end.lras_initiator is not None else None))
    arr = lambda a, dt: np.asarray(a, dtype=dt)[keep]
    for k, p in enumerate(ps):
        port = g.frames.ports[k]
        po, pr = port.leader.post, port.leader.pre
        if po.state_flags is None or po.velocities is None or po.hitlag is None:
            return None                     # too old a replay for hitstun / knockback / hitlag
        P = Player()
        P.port = int(p.port)
        P.type = int(p.type)
        P.char = CHARS[int(p.character)] if int(p.character) < len(CHARS) else str(int(p.character))
        P.code = norm_code(p.netplay.code if p.netplay else "")
        P.name = (p.netplay.name if p.netplay else "") or ""
        P.st = arr(po.state, np.int64)
        P.age = arr(po.state_age, np.float32)
        P.pct = arr(po.percent, np.float32)
        P.stocks = arr(po.stocks, np.int64)
        P.x = arr(po.position.x, np.float32)
        P.y = arr(po.position.y, np.float32)
        P.facing = arr(po.direction, np.float32)
        P.airborne = arr(po.airborne, np.int64)
        P.hitlag = arr(po.hitlag, np.float32)
        P.f1 = arr(po.state_flags[0], np.uint8)
        P.f2 = arr(po.state_flags[1], np.uint8)
        P.f4 = arr(po.state_flags[3], np.uint8)
        P.last_attack = arr(po.last_attack_landed, np.int64)
        P.last_hit_by = arr(po.last_hit_by, np.int64)
        P.kbx = arr(po.velocities.knockback_x, np.float32)
        P.kby = arr(po.velocities.knockback_y, np.float32)
        P.jx = arr(pr.joystick.x, np.float32)
        P.jy = arr(pr.joystick.y, np.float32)
        P.can_act, _ = D.can_act(P.st, P.f1, P.f4, P.hitlag, P.age)
        P.hitstun = (P.f4 & 0x02) != 0
        # Free again after being hit: a damage state (75-91) has no can-act frame of its own, the player
        # can act in it from the frame the hitstun bit clears. Measured on 25 games: when the victim is
        # still in a damage state or tumble as the bit clears, the bit lasts floor(knockback * 0.4)
        # frames or one fewer in 548 of 601 hits.
        P.free = P.can_act | ((P.st >= 75) & (P.st <= 91) & ~P.hitstun & (P.hitlag <= 0))
        # Lying on the floor counts as able to act (a getup can be chosen) but not as out of the punish.
        P.free &= ~((P.st >= 183) & (P.st <= 198))
        game["players"].append(P)
        if port.follower is not None:
            game["ics"] = True
    return game


# ── slippi-js conversions (port) ───────────────────────────────────────────────────────────────
def slippi_conversions(game, a, v):
    """Conversions by players[a] on players[v]. Indices are rows of game["frames"]."""
    A, V = game["players"][a], game["players"][v]
    frames = game["frames"]
    n = len(frames)
    out = []
    conv = move = None
    reset = 0
    last_hit_anim = None
    for i in range(n):
        vs = int(V.st[i])
        damaged, grabbed, cmd = is_damaged(vs), is_grabbed(vs), is_command_grabbed(vs)
        dmg = float(V.pct[i] - V.pct[i - 1]) if i > 0 else 0.0
        a_state = int(A.st[i])
        counter, prev_counter = float(A.age[i]), (float(A.age[i - 1]) if i > 0 else 0.0)
        if a_state != last_hit_anim or counter < prev_counter:
            last_hit_anim = None
        if damaged or grabbed or cmd:
            if conv is None:
                conv = dict(start=i, end=None, start_pct=float(V.pct[i - 1]) if i > 0 else 0.0,
                            current_pct=float(V.pct[i]), end_pct=None, moves=[], did_kill=False)
                out.append(conv)
            if dmg:
                if last_hit_anim is None:
                    move = dict(i=i, move_id=int(A.last_attack[i]), hits=0, damage=0.0)
                    conv["moves"].append(move)
                if move is not None:
                    move["hits"] += 1
                    move["damage"] += dmg
                    move["last"] = i                # row of this move's latest hit (not in slippi-js)
                last_hit_anim = int(A.st[i - 1]) if i > 0 else None
        if conv is None:
            continue
        lost = i > 0 and int(V.stocks[i - 1]) - int(V.stocks[i]) > 0
        if not lost:
            conv["current_pct"] = float(V.pct[i])
        if damaged or grabbed or cmd:
            reset = 0
        if (reset == 0 and is_in_control(vs)) or reset > 0:
            reset += 1
        term = False
        if lost:
            conv["did_kill"] = True
            term = True
        if reset > PUNISH_RESET_FRAMES:
            term = True
        if term:
            conv["end"] = i
            conv["end_pct"] = float(V.pct[i - 1]) if i > 0 else 0.0
            conv = move = None
    return out


def opening_types(game, convs_by):
    """slippi-js _populateConversionTypes: trade if both start on the same frame; counter-attack if
    the victim's own last conversion (as attacker) ended after this one started; else neutral-win.
    convs_by: {attacker index: [conv]}. Sets conv["opening"]. slippi-js compares against the end frame
    of the last conversion *handled so far* in start order whose victim is this conversion's attacker."""
    allc = [(c["start"], a, c) for a, cs in convs_by.items() for c in cs]
    allc.sort(key=lambda t: t[0])
    last_end = {}                       # victim index -> end row of its latest handled conversion
    k = 0
    while k < len(allc):
        j = k
        while j < len(allc) and allc[j][0] == allc[k][0]:
            j += 1
        grp = allc[k:j]
        trade = len(grp) >= 2
        for _, a, c in grp:
            v = 1 - a
            last_end[v] = c["end"]
            if trade:
                c["opening"] = "trade"
                continue
            # slippi-js looks up lastEndFrameByOppIdx[lastMove.playerIndex], the attacker's latest
            # conversion as victim; with no moves it falls back to this conversion's own victim
            opp_end = last_end.get(a if c["moves"] else v)
            c["opening"] = "counter-attack" if (opp_end is not None and opp_end > c["start"]) else "neutral-win"
        k = j


# ── the added fields ───────────────────────────────────────────────────────────────────────────
def _first(mask, lo, hi):
    """First index in [lo, hi) where mask is true, else None."""
    if lo >= hi:
        return None
    w = np.flatnonzero(mask[lo:hi])
    return int(lo + w[0]) if len(w) else None


def _offstage(P, i, edge):
    return abs(float(P.x[i])) > edge + 1.0 or (float(P.y[i]) < -5.0 and bool(P.airborne[i]))


def _escape_action(V, e, hi):
    """What the victim did from their first can-act frame: the first named state in the next 20 frames."""
    for t in range(e, min(hi, e + 20)):
        s = int(V.st[t])
        if s in ESCAPE_NAMES:
            return ESCAPE_NAMES[s]
        if s in ATTACK_STATES or s >= 341:
            return "attack"
        if s in GETUP:
            return GETUP[s]
    s = int(V.st[e])
    if s in (38,):
        return "tumble"
    if s in (184, 192):
        return "lying down"
    if bool(V.airborne[e]):
        return "airborne"
    return "grounded"


def _roll(A, V, t0, hi):
    """Which way a roll that starts at row t0 goes: ("in" | "away" | None, "left" | "right" | None)."""
    t1 = max(t0, min(hi - 1, t0 + 25))
    d = float(V.x[t1] - V.x[t0])
    if abs(d) < 1.0:
        return None, None
    to_att = float(A.x[t0] - V.x[t0])
    return ("in" if d * to_att > 0 else "away"), ("right" if d > 0 else "left")


def _floor(A, V, lo, hi, f):
    """What the victim did on the floor in rows [lo, hi): the tech choice (or missed tech and then
    the getup choice). {} when they never hit the floor in tumble there."""
    out = {}
    vst = V.st[lo:hi]
    hit = np.flatnonzero(np.isin(vst, list(TECH) + list(MISSED_TECH)))
    if not len(hit):
        return out
    t0 = lo + int(hit[0]); st = int(V.st[t0])
    out["floor_frame"] = f(t0)
    e = _first(V.free, t0, min(len(V.st), t0 + 240))
    out["floor_end"] = f(e)                         # first frame out of the tech / getup and able to act
    out["floor_dist"] = round(float(abs(A.x[t0] - V.x[t0])), 1)
    out["floor_att_free"] = bool(A.can_act[t0])
    if st in MISSED_TECH:
        out["floor"] = "missed tech"
        g = np.flatnonzero(np.isin(V.st[t0:hi], list(GETUP)))
        if not len(g) and e is not None and e < hi and int(V.st[e]) in (29, 30, 31, 32, 33, 34, 38):
            out["getup"] = "slid off"               # bounced off the edge of the floor into a fall
        if len(g):
            g0 = t0 + int(g[0]); name = GETUP[int(V.st[g0])]
            out["getup"], out["getup_frame"] = name, f(g0)
            if name == "getup roll":
                out["getup_dir"], out["getup_side"] = _roll(A, V, g0, hi)
    else:
        out["floor"] = TECH[st]
        if TECH[st] == "tech roll":
            out["floor_dir"], out["floor_side"] = _roll(A, V, t0, hi)
    return out


def D_action_name(st):
    import decision_points as D
    return D.action_name(st)


def annotate(game, a, v, conv):
    """Add this file's fields to one slippi conversion (in place) and return it."""
    A, V = game["players"][a], game["players"][v]
    frames = game["frames"]
    n = len(frames)
    edge = STAGES.get(game["stage"], (None, 80.0))[1]
    end = conv["end"] if conv["end"] is not None else n - 1
    moves = conv["moves"]
    f = lambda i: int(frames[i]) if i is not None else None

    for k, m in enumerate(moves):
        i = m["last"]                               # a multi-hit move is judged from its last hit
        nxt = moves[k + 1]["i"] if k + 1 < len(moves) else end + 1
        # the victim's first can-act frame after this hit, looked for up to the next hit / the end
        e = _first(V.free, i + 1, min(n, nxt + 1))
        m["escape"] = e
        m["name"] = move_name(A.char, m["move_id"])
        m["victim_pct"] = round(float(V.pct[i - 1]), 1) if i > 0 else 0.0
        m["victim_grounded"] = not bool(V.airborne[i])
        # DI stick: the victim's stick on the first frame out of hitlag (slippistats' rule)
        d = _first(V.hitlag <= 0, i + 1, min(n, i + 40))
        if d is not None:
            m["di"] = [round(float(V.jx[d]), 3), round(float(V.jy[d]), 3)]
            m["kb"] = [round(float(V.kbx[d]), 3), round(float(V.kby[d]), 3)]
        # where a practice attempt at this hit hands the victim to a script: the hit's frame, or for
        # a throw the frame before the victim is thrown (the DI is read at the release)
        t = m["i"]                                  # (a throw's first hit is its release)
        while t > 0 and 239 <= int(V.st[t - 1]) <= 243:
            t -= 1
        m["script_start"] = f(t - 1 if t < m["i"] and t > 0 else i)
        m["dx"] = round(float(V.x[i] - A.x[i]), 1)          # victim relative to attacker at the hit
        m["dy"] = round(float(V.y[i] - A.y[i]), 1)
        m["attacker_free"] = _first(A.can_act, i + 1, min(n, nxt + 1))
        m.update(_floor(A, V, i + 1, min(n, nxt), f))
        if k + 1 < len(moves):
            # a true follow-up: the next hit lands before the victim could act
            m["next_true"] = e is None or e >= nxt
            m["next_gap"] = None if e is None else int(nxt - e)      # >0: frames the victim had to act
    conv["n_moves"] = len(moves)
    conv["damage"] = round(sum(m["damage"] for m in moves), 2)
    conv["all_true"] = all(m.get("next_true", True) for m in moves)
    conv["laser_only"] = bool(moves) and all(m["name"] == "laser" for m in moves)
    conv["opener"] = moves[0]["name"] if moves else ("grab" if any(is_grabbed(int(V.st[t])) for t in range(conv["start"], min(n, conv["start"] + 3))) else "none")
    conv["start_frame"], conv["end_frame"] = f(conv["start"]), f(conv["end"])
    conv["victim_was"] = D_action_name(V.st[conv["start"] - 1]) if conv["start"] > 0 else None

    # ── the end ──
    # Everything after the last hit is judged in a short window: until one second after the victim is
    # free again (Slippi keeps the conversion open much longer, e.g. while the victim stays in the air,
    # and anything that happens that late belongs to the next exchange).
    li = moves[-1]["last"] if moves else conv["start"]
    hi = end + 1
    esc = _first(V.free, li + 1, hi)                          # victim free again
    mine = _first(A.can_act, li + 1, hi)                      # attacker free again
    w1 = min(hi, (esc if esc is not None else li) + 61)
    ending = dict(last_hit_frame=f(li), victim_escape=f(esc), attacker_free=f(mine))
    ending["advantage"] = (None if esc is None or mine is None else int(esc - mine))
    ref = mine if mine is not None else li
    ending["distance"] = round(float(np.hypot(A.x[ref] - V.x[ref], A.y[ref] - V.y[ref])), 1)
    ending["victim_pct"] = round(float(V.pct[li]), 1)
    ending["victim_escape_action"] = _escape_action(V, esc, hi) if esc is not None else None
    vst, ast = V.st[li + 1:w1], A.st[li + 1:w1]
    ending["victim_offstage"] = bool(any(_offstage(V, t, edge) for t in range(li + 1, w1, 3)))
    ending["victim_ledge"] = bool(np.isin(vst, list(LEDGE_CATCH)).any())
    techs = [TECH[int(x)] for x in vst if int(x) in TECH]
    ending["tech"] = (techs[0] if techs else ("missed tech" if np.isin(vst, list(MISSED_TECH)).any() else None))
    getups = [GETUP[int(x)] for x in vst if int(x) in GETUP]
    ending["getup"] = getups[0] if getups else None
    t0 = _first(np.isin(V.st, [200, 201, 188, 189, 196, 197]), li + 1, w1)
    if t0 is not None:
        # a tech roll or getup roll: toward or away from the attacker, by where the victim ends up
        t1 = min(n - 1, t0 + 40)
        ending["roll_dir"] = "away" if abs(float(V.x[t1] - A.x[t0])) > abs(float(V.x[t0] - A.x[t0])) else "in"
    ending["victim_shielded"] = bool((vst == SHIELD_STUN).any())
    # the attacker's attempts after the last hit: entries into an attack / grab / special state
    starts = [t for t in range(li + 1, w1)
              if (int(A.st[t]) in ATTACK_STATES or int(A.st[t]) >= 341) and A.st[t] != A.st[t - 1]]
    ending["attempts"] = len(starts)
    ending["first_attempt"] = None if not starts else int(starts[0] - li)
    ending["first_attempt_vs_escape"] = (None if not starts or esc is None else int(starts[0] - esc))
    hit_back = np.flatnonzero(np.diff(A.pct[li:w1]) > 0)
    ending["hit_back_after"] = int(hit_back[0] + 1) if len(hit_back) else None
    ending["hit_back_vs_escape"] = (None if not len(hit_back) or esc is None else int(li + hit_back[0] + 1 - esc))
    ending["attacker_died"] = bool((np.diff(A.stocks[li:hi]) < 0).any() or np.isin(A.st[li + 1:hi], list(DYING)).any())

    if conv["did_kill"]:
        label = "kill"
    elif conv["end"] is None:
        label = "game end"
    elif ending["attacker_died"]:
        label = "attacker died"
    elif ending["hit_back_after"] is not None and (ending["hit_back_vs_escape"] is None or ending["hit_back_vs_escape"] <= 15):
        label = "reversal"          # hit before, or within a quarter second of, the victim getting free
    elif ending["victim_shielded"]:
        label = "shielded"
    elif ending["tech"] or ending["getup"]:
        label = "tech chase missed"
    elif ending["victim_offstage"]:
        label = "edgeguard survived"
    elif ending["attempts"]:
        label = "whiff"
    else:
        label = "no attempt"
    ending["then_hit"] = ending["hit_back_after"] is not None      # the attacker was hit within the window
    conv["ended"] = label
    conv["ending"] = ending
    for m in moves:
        m["attacker_free"] = f(m["attacker_free"])
        m["frame"] = f(m.pop("i"))
        m["last_hit_frame"] = f(m.pop("last"))
        m["escape"] = f(m["escape"])
        m["damage"] = round(m["damage"], 2)
    return conv


def game_conversions(path, code=None, port=None, extra=None):
    """Everything for one game: {meta..., conversions: [...]} or {skip: reason}. The player ("me")
    is named by connect code or by port (0-3). extra(game, me): called with the loaded frames
    (load()) and the player's index, for a caller that reads more from them (practice.py)."""
    try:
        game = load(path)
    except Exception as e:                                   # a corrupt or unreadable file
        return dict(path=str(path), skip=f"unreadable: {type(e).__name__}: {str(e)[:80]}")
    if game is None:
        return dict(path=str(path), skip="not a 1v1 with full frame data")
    P = game["players"]
    if any(p.type != 0 for p in P):
        return dict(path=str(path), skip="not two human ports")
    me = None
    if code:
        want = norm_code(code)
        hits = [k for k, p in enumerate(P) if p.code == want]
        if len(hits) != 1:
            return dict(path=str(path), skip="player code not in this game")
        me = hits[0]
    elif port is not None:
        hits = [k for k, p in enumerate(P) if p.port == port]
        if len(hits) != 1:
            return dict(path=str(path), skip="no player on that port")
        me = hits[0]
    by = {a: slippi_conversions(game, a, 1 - a) for a in (0, 1)}
    opening_types(game, by)
    frames = game["frames"]
    if extra is not None:
        extra(game, me)
    out = []
    for a in (0, 1):
        for c in by[a]:
            annotate(game, a, 1 - a, c)
            c["by"] = "me" if a == me else ("opp" if me is not None else f"p{a}")
            c.pop("start"), c.pop("end")
            out.append(c)
    out.sort(key=lambda c: c["start_frame"])
    stage = STAGES.get(game["stage"], (f"stage {game['stage']}", None))[0]
    return dict(path=str(path), start_at=game["start_at"], stage=stage, version=".".join(map(str, game["version"])),
                first_frame=int(frames[0]), last_frame=int(frames[-1]), end=game["end"], ics=game["ics"],
                me=me, players=[dict(port=p.port, char=p.char, code=p.code, name=p.name,
                                     stocks_end=int(p.stocks[-1]), pct_end=round(float(p.pct[-1]), 1),
                                     damage_taken=round(float(np.clip(np.diff(p.pct), 0, None).sum()), 1),
                                     stocks_lost=int(np.clip(-np.diff(p.stocks), 0, None).sum())) for p in P],
                conversions=out)


def _work(args):
    return game_conversions(*args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slp", nargs="?")
    ap.add_argument("--dir")
    ap.add_argument("--code", help="the player's connect code (their conversions are marked 'me')")
    ap.add_argument("--out")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="newest N games only")
    a = ap.parse_args()
    if a.slp:
        r = game_conversions(a.slp, a.code)
        if "skip" in r:
            sys.exit(r["skip"])
        P = r["players"]
        print(f"{r['stage']}  {P[0]['char']} ({P[0]['code']}) vs {P[1]['char']} ({P[1]['code']})  frames {r['first_frame']}..{r['last_frame']}")
        for c in r["conversions"]:
            e = c["ending"]
            mv = " > ".join(f"{m['name']}{'' if m.get('next_true', True) else ' |'}" for m in c["moves"]) or c["opener"]
            print(f"  {c['start_frame']:>6} {c['by']:>3} {c['opening']:<14} {c['start_pct']:>5.0f}% +{c['damage']:<5.1f} "
                  f"{c['ended']:<18} adv {str(e['advantage']):>5} dist {e['distance']:>5}  {mv}")
        return
    files = sorted(Path(os.path.expanduser(a.dir)).rglob("*.slp"), key=lambda p: p.stat().st_mtime, reverse=True)
    if a.limit:
        files = files[:a.limit]
    from concurrent.futures import ProcessPoolExecutor
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = kept = 0
    skips = {}
    with ProcessPoolExecutor(max_workers=max(1, min(a.jobs, 8))) as ex, open(out, "w") as fh:
        for r in ex.map(_work, [(str(p), a.code) for p in files], chunksize=8):
            n += 1
            if "skip" in r:
                key = r["skip"].split(":")[0]
                skips[key] = skips.get(key, 0) + 1
                continue
            kept += 1
            fh.write(json.dumps(r) + "\n")
            if n % 200 == 0:
                print(f"  {n}/{len(files)}", flush=True)
    print(f"{kept} games written to {out}; skipped: {skips}")


if __name__ == "__main__":
    main()
