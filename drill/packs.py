#!/usr/bin/env python3
"""Practice packs: games the master bots play in the simulator, with the bot on the player's side
under the player's own connect code, so Drill lists their punish situations like the player's own.
For practising against characters the player has few (or no) games against.

A pack game is made from one of the player's own recent games as the template (stage, ports,
the player's character and code); the opponent's character is replaced, and both sides are played
by Drill's models. It is written to <home>/packs/<ME>_vs_<OPP>/, which the server scans beside the
replay folder.

  python3 drill/packs.py --code "WAVE#666" --me FALCO --opps SHEIK,PEACH,MARTH --games 6
  python3 drill/packs.py --code "WAVE#666" --me FALCO --opps all --games 4 --jobs 4
"""
import argparse, json, os, random, struct, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "tools")]

LEGAL = ("Battlefield", "Final Destination", "Dream Land", "Yoshi's Story", "Fountain of Dreams", "Pokémon Stadium")
FRAME_EVENTS = (0x37, 0x38, 0x3A, 0x3B, 0x3C)


def raw_span(data):
    """(offset of the raw element's length field, offset of its first byte, its length)."""
    i = data.index(b"raw[$U#l") + 8
    return i, i + 4, struct.unpack_from(">I", data, i)[0]


def events(data):
    """(offset, command, payload size) of each event of a .slp's raw element."""
    _, o, n = raw_span(data)
    end = o + n
    assert data[o] == 0x35
    size = data[o + 1]
    sizes = {data[k]: struct.unpack_from(">H", data, k + 1)[0] for k in range(o + 2, o + 1 + size, 3)}
    yield o, 0x35, size
    o += 1 + size
    while o < end:
        c = data[o]
        yield o, c, sizes[c]
        o += 1 + sizes[c]


def make_template(src, me_code, opp_char, out, seed=None):
    """A copy of the player's game `src` with the other port's character replaced (first costume,
    no name or code). Returns the opponent's port."""
    from conversions import norm_code
    from sim_play import EXT_TO_MELEE
    ext = {v: k for k, v in EXT_TO_MELEE.items()}
    data = bytearray(Path(src).read_bytes())
    start = next(o for o, c, _ in events(data) if c == 0x36) + 1          # the Game Start payload
    ports = [i for i in range(4) if data[start + 0x65 + 0x24 * i] != 3]
    code = lambda i: norm_code(bytes(data[start + 0x220 + 0xA * i:start + 0x22A + 0xA * i]).split(b"\0")[0].decode("shift_jis", "replace"))
    mine = [i for i in ports if code(i) == norm_code(me_code)]
    if len(ports) != 2 or len(mine) != 1:
        raise ValueError(f"{src}: not a 1v1 with {me_code} in it")
    opp = next(i for i in ports if i != mine[0])
    data[start + 0x64 + 0x24 * opp] = ext[opp_char]
    data[start + 0x67 + 0x24 * opp] = 0
    name = f"{opp_char.title()} bot".encode("ascii")[:30]
    data[start + 0x1A4 + 0x1F * opp:start + 0x1A4 + 0x1F * (opp + 1)] = name.ljust(0x1F, b"\0")
    data[start + 0x220 + 0xA * opp:start + 0x220 + 0xA * (opp + 1)] = bytes(0xA)
    Path(out).write_bytes(data)
    return opp


def with_template_head(template, game, out):
    """`game` (written by the sim's SlpWriter: no code list) with everything the template has
    before its first frame (Game Start, the code list: neutral spawns, UCF), so the simulator
    replays it from the same start."""
    t, g = Path(template).read_bytes(), Path(game).read_bytes()
    _, t0, _ = raw_span(t)
    t_first = next(o for o, c, _ in events(t) if c in FRAME_EVENTS)
    gl, g0, gn = raw_span(g)
    g_first = next(o for o, c, _ in events(g) if c in FRAME_EVENTS)
    raw = t[t0:t_first] + g[g_first:g0 + gn]
    Path(out).write_bytes(g[:gl] + struct.pack(">I", len(raw)) + raw + g[g0 + gn:])


def set_metadata(path):
    """Give a written game the metadata the library reads (when it was made, its last frame)."""
    import datetime
    d = Path(path).read_bytes()
    _, o, n = raw_span(d)
    last = max(struct.unpack_from(">i", d, off + 1)[0] for off, c, _ in events(d) if c == 0x3A)
    md = b""
    for k, v in (("startAt", datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
                 ("lastFrame", int(last)), ("playedOn", "mimic-drill-pack")):
        kb = k.encode()
        md += b"U" + bytes([len(kb)]) + kb + (b"l" + struct.pack(">i", v) if isinstance(v, int)
                                              else b"SU" + bytes([len(v)]) + v.encode())
    Path(path).write_bytes(d[:o + n] + b"U\x08metadata{" + md + b"}}")


def _one(job):
    template, policies, seed, out = job
    from sim_play import play_match
    tmp = out + ".part"
    r = play_match((template, policies, seed, tmp, 1.0, "online"))
    with_template_head(template, tmp, out)
    set_metadata(out)
    os.remove(tmp)
    return dict(r, out=out)


def pick_templates(library, me_code, me_char):
    """The player's newest game as `me_char` on each legal stage, from the server's library cache."""
    out = {}
    for key, h in sorted(library.items(), key=lambda kv: kv[1].get("start") or "", reverse=True):
        if "error" in h or len(h.get("players", ())) != 2 or h.get("stage") not in LEGAL or h["stage"] in out:
            continue
        ver = tuple(int(x) for x in h["version"].split("."))
        me = [p for p in h["players"] if p.get("code") == me_code]
        if not me or me[0]["char"] != me_char or not (3, 18, 0) <= ver < (3, 20, 0) or (h.get("frames") or 0) < 3000:
            continue
        path = key.split("|")[0]
        if os.path.isfile(path):
            out[h["stage"]] = path
    return out


def make(home, me_code, me_char, opps, games=6, jobs=4, seed=0, progress=print):
    import serve
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    home = Path(home)
    library = json.loads((home / "library.json").read_text())
    tpl = pick_templates(library, me_code, me_char)
    if not tpl:
        raise SystemExit(f"no recent {me_char} game of {me_code} to start from")
    rng = random.Random(seed)
    work = []
    for opp in opps:
        if opp not in serve.POLICY or opp == "POPO":
            progress(f"no model for {opp}; skipped")
            continue
        d = home / "packs" / f"{me_char}_vs_{opp}"
        (home / "packs" / "templates").mkdir(parents=True, exist_ok=True)
        d.mkdir(parents=True, exist_ok=True)
        have = len(list(d.glob("*.slp")))
        stages = list(tpl)
        rng.shuffle(stages)
        for n in range(have, games):
            stage = stages[n % len(stages)]
            t = home / "packs" / "templates" / f"{me_char}_vs_{opp}_{stage.replace(' ', '').replace(chr(39), '')}.slp"
            if not t.exists():
                make_template(tpl[stage], me_code, opp, t)
            pol = {me_char: str(serve.policy_dir(me_char)), opp: str(serve.policy_dir(opp))}
            work.append((str(t), pol, rng.getrandbits(16), str(d / f"pack_{int(time.time())}_{n:02d}.slp")))
    if not work:
        return []
    done = []
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(_one, work):
            done.append(r)
            progress(f"{Path(r['out']).parent.name}/{Path(r['out']).name}: {r['frames']} frames, {r['final']}")
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", required=True, help="the player's connect code")
    ap.add_argument("--me", required=True, help="the player's character, e.g. FALCO")
    ap.add_argument("--opps", required=True, help="comma-separated characters, or 'all'")
    ap.add_argument("--games", type=int, default=6, help="games per opponent character (existing ones count)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--home", default=os.environ.get("COACH_HOME") or os.environ.get("DRILL_HOME") or str(Path.home() / ".cache" / "mimic-coach"))
    a = ap.parse_args()
    import serve
    opps = [c for c in serve.POLICY if c != a.me] if a.opps == "all" else [c.strip().upper() for c in a.opps.split(",")]
    t = time.time()
    done = make(a.home, a.code, a.me.upper(), opps, a.games, a.jobs, a.seed)
    print(f"{len(done)} games in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
