#!/usr/bin/env python3
"""A stand-in for the native sim's --env mode, for testing rlvr/sim/melee_sim.py without the game.

Speaks the same wire format (see MeleeSim and the host's replay_host.cpp) and answers every pad
message with one frame whose events echo what it was sent:
  Frame Start (0x3A): frame, the seed it got for that frame (0 when none came)
  Pre-Frame  (0x37) for port 0: frame, port, follower, then the 32 pad bytes
  Post-Frame (0x38) for port 0: frame, port, follower, 1 if a placement came with it, then the
                                80 placement bytes
Like the real host, it refuses arguments it doesn't know, and reads a seed only when started with
the per-frame-seeds flag (FAKE_SIM_OLD=1: behave like a build from before that flag existed).
FAKE_SIM_FRAMES: frames before the match ends (default 50). FAKE_SIM_DIE_AT / FAKE_SIM_HANG_AT:
exit / stop answering when that frame is due.
"""
import os, struct, sys, time

SEEDS_FLAG = "--env-" + "frame-seeds"    # (spelled apart so this file doesn't look like a new sim build)
KNOWN = {"--iso": 1, "--headless": 0, "--fast": 0, "--card-dir": 1, "--env-template": 1, "--env-fds": 1,
         "--env-seed": 1, "--env-online-rng": 0, "--no-audio": 0, "--no-render": 0, "--log-file": 1}


def main():
    args, opts, i = sys.argv[1:], {}, 0
    old = os.environ.get("FAKE_SIM_OLD") == "1"
    while i < len(args):
        a = args[i]
        if a == SEEDS_FLAG and not old:
            opts[a] = True
            i += 1
        elif a in KNOWN:
            opts[a] = args[i + 1] if KNOWN[a] else True
            i += 1 + KNOWN[a]
        else:
            sys.stderr.write(f"unknown argument {a}\n")
            sys.exit(1)
    rfd, wfd = (int(x) for x in opts["--env-fds"].split(","))
    r, w = os.fdopen(rfd, "rb", buffering=0), os.fdopen(wfd, "wb", buffering=0)

    def read(n):
        buf = b""
        while len(buf) < n:
            c = r.read(n - len(buf))
            if not c:
                sys.exit(0)
            buf += c
        return buf

    def message():
        """(seed or None, placement bytes or None, pads)"""
        seed = place = None
        wire = read(32)
        if SEEDS_FLAG in opts and wire[:4] == b"\xff\xffSD":
            seed = struct.unpack("<I", wire[4:8])[0]
            wire = wire[8:] + read(8)
        if wire[:4] == b"\xff\xffPL":
            place = wire[4:] + read(52)
            s2, _, wire = message()
            seed = s2 if s2 is not None else seed
        return seed, place, wire

    total = int(os.environ.get("FAKE_SIM_FRAMES", "50"))
    die, hang = (int(os.environ.get(k, "-99999")) for k in ("FAKE_SIM_DIE_AT", "FAKE_SIM_HANG_AT"))
    ev = lambda c, p: bytes([c]) + struct.pack("<I", len(p)) + p
    for n in range(total + 1):
        frame = -123 + n
        seed, place, pads = message()
        if frame == die:
            sys.exit(3)
        if frame == hang:
            time.sleep(3600)
        if n == total:
            w.write(struct.pack("<II", 2, 0))
            return
        head = struct.pack(">i", frame)
        blob = (ev(0x3A, head + struct.pack(">I", seed or 0)) + ev(0x37, head + b"\0\0" + pads)
                + ev(0x38, head + b"\0\0" + bytes([place is not None]) + (place or b"")))
        w.write(struct.pack("<II", 1, len(blob)) + blob)


if __name__ == "__main__":
    main()
