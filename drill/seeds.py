"""The random-number seed of every frame of an online game, for replaying it in the sim.

Slippi netplay overwrites the game's RNG seed on every frame and records it (Frame Start). The sim
has to run each frame on the same seed or anything random (tumble animations, some hitboxes' sound
and angle picks, Peach's turnips, ...) comes out differently, the game drifts from the recording,
the recorded inputs stop fitting and the match can even end early.

The sim's own "online" rule, ((frame + 123) << 16) | the match's low 16 bits, is what Slippi up to
3.19 writes, as long as its counter keeps step with the frame index. Measured on the owner's 281
online games of 2026-10..12 (2026-12-09):
  - 222 follow that rule on every frame;
  - 26 follow it up to some frame, then the counter jumps ahead (by 53..4256) and stays ahead;
  - all 33 recorded as Slippi 3.20 hold that value passed through MurmurHash3's 32-bit finalizer.
So Drill gives the sim each frame's recorded seed (MeleeSim(frame_seeds=True)); with them a 3.20
game and two with jumps replay exactly end to end, where the rule alone drifted at frames 1569,
3237 and 12164. Past the recording's last frame the seeds continue the recording's rule.

A sim built before 2026-12-09 can't take seeds: games that follow the plain rule still work on it,
the others are refused with SIM_TOO_OLD (not replayed wrongly).
"""
import struct
from pathlib import Path

M = 0xFFFFFFFF
FIRST = -123
SIM_TOO_OLD = ("This game needs a newer build of Drill's simulator to be played out exactly. "
               "Rebuild it (bash tools/build_native_sim.sh), then start Drill again.")


def fmix32(h):
    """MurmurHash3's 32-bit finalizer."""
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & M
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & M
    return h ^ (h >> 16)


def unfmix32(h):
    """fmix32's inverse (it is a bijection on 32-bit values)."""
    h ^= h >> 16
    h = (h * 0x7ED1B41D) & M      # 0xC2B2AE35's inverse mod 2**32
    h ^= (h >> 13) ^ (h >> 26)
    h = (h * 0xA5CB9243) & M      # 0x85EBCA6B's inverse
    return h ^ (h >> 16)


def frame_seeds(slp):
    """{frame: seed} from a .slp's Frame Start events (a rolled-back frame's copies hold the same seed)."""
    d = Path(slp).read_bytes()
    i = d.find(b"raw[$U#l")
    if i < 0:
        raise ValueError("not a Slippi replay (no raw element)")
    n = struct.unpack_from(">I", d, i + 8)[0]
    i += 12
    end = i + n if n else len(d)
    if d[i] != 0x35:
        raise ValueError("not a Slippi replay (no event sizes)")
    sizes = {d[i + 2 + 3 * k]: struct.unpack_from(">H", d, i + 3 + 3 * k)[0] for k in range((d[i + 1] - 1) // 3)}
    i += 1 + d[i + 1]
    out = {}
    while i < end and d[i] in sizes:
        if d[i] == 0x3A:
            f, s = struct.unpack_from(">iI", d, i + 1)
            out[f] = s
        i += 1 + sizes[d[i]]
    return out


class Seeds:
    """seeds(frame) -> that frame's seed: the recorded one, or past the recording's end the next in
    its rule. `rule`: "online" (the sim's own rule fits every frame), "jumps" (that rule, with the
    counter jumping ahead), "hashed" (Slippi 3.20), "other" (anything else: an offline game, or a
    rule not seen yet). `plain`: a sim without per-frame seeds replays this game correctly."""

    def __init__(self, rec):
        self.rec = rec = dict(rec)
        if not rec:
            raise ValueError("the replay has no frames")
        fs = sorted(rec)
        self.first, self.last = fs[0], fs[-1]
        base = rec[self.first] & 0xFFFF
        want = lambda f, d=0: (((f - FIRST + d) << 16) | base) & M
        if all(rec[f] == want(f) for f in fs):
            self.rule = "online"
        elif all(rec[f] & 0xFFFF == base and rec[f] >> 16 >= f - FIRST for f in fs):
            self.rule = "jumps"
        elif len({unfmix32(rec[f]) & 0xFFFF for f in fs}) == 1:   # unhashed, the low 16 bits are the match's
            self.rule = "hashed"
        else:
            self.rule = "other"
        self.plain = self.rule == "online" and self.first == FIRST

    def __call__(self, f):
        s = self.rec.get(f)
        if s is not None:
            return s
        step = (f - self.last) << 16
        if self.rule == "hashed":
            return fmix32((unfmix32(self.rec[self.last]) + step) & M)
        return (self.rec[self.last] + step) & M

    @classmethod
    def of(cls, slp):
        return cls(frame_seeds(slp))


def open_sim(slp, seeds, iso=None, **kw):
    """(sim, seed_of): a MeleeSim that replays `slp`, and the function giving the seed to send with
    each frame's pads (None on a sim without per-frame seeds, which then runs its own rule; such a
    sim is refused for games its rule doesn't fit)."""
    from rlvr.sim.melee_sim import MeleeSim, has_frame_seeds
    if iso:
        kw["iso"] = iso
    if has_frame_seeds(kw.get("exe")):
        return MeleeSim(slp, seed=seeds(FIRST), rng="online", frame_seeds=True, **kw), seeds
    if not seeds.plain:
        raise RuntimeError(SIM_TOO_OLD)
    return MeleeSim(slp, seed=seeds(FIRST), rng="online", **kw), lambda f: None


NO_SIM = "The simulator isn't built on this machine yet (bash tools/build_native_sim.sh)."
_PLAIN = {}


def sim_note(slp=None):
    """Why the sim on this machine can't replay this game (any game, without `slp`: only when there
    is no sim at all), or None."""
    from rlvr.sim.melee_sim import DEFAULT_EXE, has_frame_seeds
    if not Path(DEFAULT_EXE).is_file():
        return NO_SIM
    if slp is None or has_frame_seeds():
        return None
    if slp not in _PLAIN:
        try:
            _PLAIN[slp] = Seeds.of(slp).plain
        except Exception:
            _PLAIN[slp] = True      # unreadable here: let the request itself say why
    return None if _PLAIN[slp] else SIM_TOO_OLD


def clock(frame):
    s = max(0, frame) / 60
    return f"{int(s // 60)}:{int(s % 60):02d}"


def lost_sync(moment, ended=None, differs=None):
    """What to tell the player when the sim's replay of the game didn't reach `moment` (frames).
    ended: the frame the match ended on in the sim; differs: the first frame whose state wasn't the
    recording's."""
    if differs is not None:
        msg = (f"The simulator's replay of this game stops matching the recording at {clock(differs)} "
               f"(frame {differs})")
        if ended is not None:
            msg += f", and the game ends there at {clock(ended)}, before this moment"
        return msg + f". Moments before {clock(differs)} can still be played out."
    if ended is not None:
        return f"In the simulator this game ends at {clock(ended)} (frame {ended}), before this moment (frame {moment})."
    return "The simulator stopped before reaching this moment."
