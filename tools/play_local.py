#!/usr/bin/env python3
"""Play MIMIC bots yourself, locally: you on a GameCube controller (Wii U adapter) in one port, one or more
bots in others, one realtime Dolphin window. Matches repeat until you close Dolphin or press Ctrl-C.

    python3 tools/play_local.py                      # you on port 1 vs fox-master (current) on port 2
    python3 tools/play_local.py --bot-ports 2,3      # you vs two fox-masters (turn on Team Battle for a 2v1)

The models are 1v1: every bot is fed only itself and you, so with two bots each one ignores the other.
You pick your character, press Start and choose the stage. Each bot locks in its character and then leaves its
cursor alone, so you can switch on Team Battle and put the bots on one team without them undoing it.
The adapter needs the udev rule (/etc/udev/rules.d/51-gcadapter.rules) and no other Dolphin holding it.
"""
from __future__ import annotations

import argparse
import copy
import logging
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
import melee  # noqa: E402

from tools.inference_utils import (  # noqa: E402
    load_inference_context, load_mimic_model, build_frame, build_frame_p2,
    PlayerState, decode_and_press, set_cond_temperature,
)
from tools.play import _jukebox_off, _make_ctx, _safe_stop  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
FOX_MASTER = REPO / "runs" / "fox-M-bc2-mlr01-s1.rl3-lr2e5-u200-s1" / "policy"   # fox-master since 2026-11-16
COSTUMES = (0, 3, 1)   # a different costume per bot so they can be told apart in free-for-all

log = logging.getLogger("mimic.play_local")
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")


class Bot:
    def __init__(self, console, port, human_port, costume):
        self.port, self.costume = port, costume
        self.ctrl = melee.Controller(console=console, port=port, type=melee.ControllerType.STANDARD)
        self.menu = melee.MenuHelper()
        # Frames are built from the sorted-port perspective of a two-player view: the lower port is "p1".
        self.build = build_frame if port < human_port else build_frame_p2
        self.pair = (port, human_port)
        self.state = None
        self.locked = False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", type=Path, default=FOX_MASTER,
                    help="policy dir with model.pt + norm JSONs (default: fox-master)")
    ap.add_argument("--character", default="FOX", help="the bots' character")
    ap.add_argument("--human-port", type=int, default=1)
    ap.add_argument("--bot-ports", default="2", help="comma-separated, e.g. 2,3")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--dolphin-path", type=Path, default=REPO / "emulator/squashfs-root/usr/bin/dolphin-emu")
    ap.add_argument("--iso-path", type=Path, default=REPO / "melee.iso")
    ap.add_argument("--replay-dir", type=Path, default=REPO / "replays" / "local")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    bot_ports = [int(p) for p in a.bot_ports.split(",") if p.strip()]
    if a.human_port in bot_ports or len(set(bot_ports)) != len(bot_ports) or not 1 <= len(bot_ports) <= 3:
        sys.exit("--bot-ports: 1-3 distinct ports, none of them --human-port")

    model, cfg = load_mimic_model(str(a.policy / "model.pt"), a.device)
    set_cond_temperature(model, a.temperature)
    ctx = _make_ctx(load_inference_context(a.policy), cfg)
    char = melee.Character[a.character]
    log.info("bots: %s (%s) on port(s) %s, you on port %d (GameCube adapter)",
             a.policy.parent.name, a.character, ",".join(map(str, bot_ports)), a.human_port)

    a.replay_dir.mkdir(parents=True, exist_ok=True)
    console = melee.Console(
        path=str(a.dolphin_path), is_dolphin=True,
        tmp_home_directory=True, copy_home_directory=False,
        blocking_input=True, online_delay=0, setup_gecko_codes=True,
        fullscreen=False, save_replays=True, replay_dir=str(a.replay_dir),
    )
    _jukebox_off(console)
    melee.Controller(console=console, port=a.human_port, type=melee.ControllerType.GCN_ADAPTER)
    bots =[Bot(console, p, a.human_port, COSTUMES[i]) for i, p in enumerate(bot_ports)]
    console.run(iso_path=str(a.iso_path))
    if not console.connect():
        sys.exit("could not connect to Dolphin")
    for b in bots:
        b.ctrl.connect()
    log.info("Dolphin is up: pick your character, press Start, choose a stage")

    def shutdown(*_):
        try:
            _safe_stop(console)
        finally:
            sys.exit(0)
    signal.signal(signal.SIGINT, shutdown)

    in_game = False
    matches = 0
    stocks = {}             # last in-game stock count per port
    tally = {"you": 0, "bots": 0}
    while True:
        try:
            gs = console.step()
        except (melee.slippstream.EnetDisconnected, EOFError):
            gs = None
        if gs is None:          # Dolphin closed
            break
        if gs.menu_state not in (melee.Menu.IN_GAME, melee.Menu.SUDDEN_DEATH):
            if in_game:
                in_game = False
                mine = stocks.get(a.human_port, 0)
                theirs = sum(stocks.get(p, 0) for p in bot_ports)
                winner = "you" if mine > 0 and theirs == 0 else "bots" if mine == 0 and theirs > 0 else None
                if winner:
                    tally[winner] += 1
                log.info("match %d over: %s  (you %d - bots %d)", matches,
                         f"{winner} won" if winner else "no result", tally["you"], tally["bots"])
            css = gs.menu_state == melee.Menu.CHARACTER_SELECT
            for b in bots:
                if css:
                    ps = gs.players.get(b.port)
                    if ps is not None and ps.character is char and ps.coin_down:
                        b.locked = True
                    if b.locked:        # hands off: you may change its team
                        b.ctrl.release_all()
                        b.ctrl.flush()
                        continue
                else:
                    b.locked = False    # pick again after the next game
                b.menu.menu_helper_simple(gs, b.ctrl, char, melee.Stage.FINAL_DESTINATION,
                                          costume=b.costume, autostart=False)
                b.ctrl.flush()
            continue
        if not in_game:
            in_game = True
            matches += 1
            for b in bots:
                b.state = PlayerState(model, cfg.max_seq_len, a.device, ctx=ctx)
            log.info("match %d starting%s", matches, " (teams)" if gs.is_teams else "")
        stocks = {p: int(ps.stock) for p, ps in gs.players.items()}
        for b in bots:
            if b.port not in gs.players or a.human_port not in gs.players:
                continue        # e.g. this bot is out of stocks
            view = copy.copy(gs)
            view.players = {p: gs.players[p] for p in b.pair}
            frame = b.build(view, b.state.prev_sent, ctx)
            if frame is None:
                continue
            b.state.push_frame(frame)
            b.state.prev_sent, _, _ = decode_and_press(b.ctrl, b.state.predict(), b.state.prev_sent,
                                                       temperature=a.temperature)
        if gs.frame % 600 == 0 and a.human_port in gs.players:
            me = gs.players[a.human_port]
            others = "  ".join(f"bot{p} {gs.players[p].stock} stk {gs.players[p].percent:.0f}%"
                               for p in bot_ports if p in gs.players)
            log.info("you %d stk %.0f%%  |  %s", me.stock, me.percent, others)
    log.info("Dolphin closed after %d match(es): you %d - bots %d", matches, tally["you"], tally["bots"])
    try:
        _safe_stop(console)
    except Exception:
        pass


if __name__ == "__main__":
    main()
