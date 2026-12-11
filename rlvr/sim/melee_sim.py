"""Native (decomp) Melee as an RL environment: one headless game per OS process.

The game (built by tools/build_native_sim.sh) runs as a separate process in `--env` mode: it enters
a live match straight from a template .slp's game info (characters, costumes, stage, rules) and
gameplay-code list, with no menus, and takes every pad from us. After each engine frame it sends
that frame's Slippi events (frame start, pre-frame and post-frame per player), the same records a
.slp holds, then blocks for the next pads. Pads sent after observing frame f land on frame f+1,
the same as Dolphin + libmelee with blocking input (measured) and the BC shard alignment
(target[i] = buttons[i+1]).

One game per process is a hard constraint, not a choice: the game maps console RAM at the fixed
address 0x80000000 and keeps all state in globals.

Pads are raw controller values, exactly what PADRead returns on hardware (and what Slippi records
as the pre-frame "raw" fields): the game does its own clamping and deadzones.

On Windows (the sim built by tools/build_native_sim_windows.ps1) the stream runs over the child's
stdin and stdout (`--env-fds 0,1`) with a reader thread, since Windows can't hand a child other pipe
descriptors or select() on a pipe. Linux keeps the two private pipes.

    sim = MeleeSim("replays/some_1v1.slp")
    frame = sim.reset()
    while not sim.done:
        frame = sim.step([Pad(), Pad(), Pad(), Pad()])
"""
import os
import queue
import select
import struct
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_WINDOWS = os.name == "nt"
# DRILL_SIM_EXE: the built sim's absolute path (the Drill desktop app keeps it in its data dir, built
# by tools/build_native_sim_windows.ps1); otherwise this checkout's sim/.
DEFAULT_EXE = (Path(os.environ["DRILL_SIM_EXE"]) if os.environ.get("DRILL_SIM_EXE") else
               REPO / ("sim/melee-unlocked/build-win/port/linux/melee_linux.exe" if _WINDOWS else
                       "sim/melee-unlocked/build-linux/port/linux/melee_linux"))
DEFAULT_ISO = REPO / "melee.iso"

FRAME_START, PRE_FRAME, POST_FRAME, FRAME_BOOKEND = 0x3A, 0x37, 0x38, 0x3C
KIND_FRAME, KIND_DONE = 1, 2

# PADStatus button bits
BTN = {"DL": 0x0001, "DR": 0x0002, "DD": 0x0004, "DU": 0x0008, "Z": 0x0010, "R": 0x0020,
       "L": 0x0040, "A": 0x0100, "B": 0x0200, "X": 0x0400, "Y": 0x0800, "START": 0x1000}


@dataclass
class Pad:
    """One raw controller state. Sticks are signed (-128..127, 0 = neutral), triggers 0..255."""
    button: int = 0
    stick_x: int = 0
    stick_y: int = 0
    sub_x: int = 0
    sub_y: int = 0
    trigger_l: int = 0
    trigger_r: int = 0

    def pack(self):
        return struct.pack("<Hbbbbbb", self.button, self.stick_x, self.stick_y, self.sub_x,
                           self.sub_y, self.trigger_l - 256 if self.trigger_l > 127 else self.trigger_l,
                           self.trigger_r - 256 if self.trigger_r > 127 else self.trigger_r)


@dataclass
class Frame:
    """One engine frame's Slippi events. Payloads exclude the command byte (offsets = spec - 1)."""
    index: int
    pre: dict = field(default_factory=dict)    # (port, follower) -> pre-frame payload
    post: dict = field(default_factory=dict)   # (port, follower) -> post-frame payload
    events: list = field(default_factory=list)  # [(command, payload)] in emission order


def parse_events(blob):
    out, i = [], 0
    while i + 5 <= len(blob):
        c = blob[i]
        n = struct.unpack_from("<I", blob, i + 1)[0]
        out.append((c, blob[i + 5:i + 5 + n]))
        i += 5 + n
    return out


def to_frames(events):
    frames, cur = [], None
    for c, p in events:
        if c == FRAME_START:
            cur = Frame(struct.unpack_from(">i", p)[0])
        if cur is None:
            continue
        cur.events.append((c, p))
        if c == PRE_FRAME:
            cur.pre[(p[4], p[5])] = p
        elif c == POST_FRAME:
            cur.post[(p[4], p[5])] = p
        elif c == FRAME_BOOKEND:   # the previous frame's; it trails into the next message
            frames.append(cur)
            cur = None
    if cur is not None:
        frames.append(cur)
    return frames


class _PipeReader:
    """Reads a pipe on a thread (Windows has no select() on pipes): read(n, timeout) waits up to
    `timeout` seconds for each chunk, b"" at end of stream."""

    def __init__(self, f):
        self._q = queue.SimpleQueue()
        self._buf = bytearray()
        self._eof = False
        threading.Thread(target=self._run, args=(f,), daemon=True).start()

    def _run(self, f):
        try:
            while True:
                chunk = f.read(1 << 16)
                if not chunk:
                    break
                self._q.put(chunk)
        except (OSError, ValueError):
            pass
        self._q.put(b"")

    def read(self, n, timeout):
        while len(self._buf) < n and not self._eof:
            try:
                chunk = self._q.get(timeout=timeout)
            except queue.Empty:
                raise TimeoutError from None
            if not chunk:
                self._eof = True
            self._buf += chunk
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out


_FRAME_SEEDS = {}


def has_frame_seeds(exe=None):
    """Whether this sim build takes per-frame seeds (MeleeSim(frame_seeds=True)): builds from before
    2026-12-09 don't know the flag."""
    exe = Path(exe or DEFAULT_EXE)
    try:
        key = (str(exe), exe.stat().st_mtime_ns)
    except OSError:
        return False
    if key not in _FRAME_SEEDS:
        _FRAME_SEEDS[key] = b"--env-frame-seeds" in exe.read_bytes()
    return _FRAME_SEEDS[key]


def has_tech_option(exe=None):
    """Whether this sim build takes a forced tech choice per fighter (send(..., tech=)): builds from
    before 2026-12-10 don't."""
    exe = Path(exe or DEFAULT_EXE)
    try:
        key = (str(exe), exe.stat().st_mtime_ns, "tk")
    except OSError:
        return False
    if key not in _FRAME_SEEDS:
        _FRAME_SEEDS[key] = b"MIMIC-TK" in exe.read_bytes()
    return _FRAME_SEEDS[key]


TECH = {None: 0, "game": 0, "in place": 1, "forward": 2, "back": 3, "miss": 4}


class MeleeSim:
    def __init__(self, template_slp, exe=DEFAULT_EXE, iso=DEFAULT_ISO, seed=None, rng="offline",
                 audio=False, render=None, log_path=None, timeout=30.0, frame_seeds=False):
        self.template = str(Path(template_slp).resolve())
        self.exe = Path(exe).resolve()
        self.iso = str(Path(iso).resolve())
        # rng="offline": Melee's own RNG chain, set to `seed` at frame -123 (None: the setup's).
        # rng="online": Slippi netplay's per-frame seed ((frame+123) << 16 | seed & 0xFFFF), as
        # in the online games the bot plays.
        if rng not in ("offline", "online"):
            raise ValueError(f"rng must be 'offline' or 'online', not {rng!r}")
        self.seed = seed
        self.rng = rng
        # frame_seeds: reset/step/send/place take `seed`, the RNG seed of the frame those pads are
        # for; that frame runs on it instead of the rule's. For replaying an online recording with
        # the seeds it holds (Slippi 3.20 changed the rule, and its counter can skip ahead mid-game;
        # drill/seeds.py). Needs a sim built from the current tools/patches: an older one exits
        # at once on the flag (has_frame_seeds() tells).
        self.frame_seeds = frame_seeds
        # Speed: audio mixing never touches game state (exact without it, ~3x faster). Skipping the
        # render pass is exact under online RNG (overwritten every frame) but shifts the offline
        # RNG stream (some effects draw random numbers while rendering), so by default it is
        # skipped only for rng="online" (~8.5x faster with audio off). Measured 2026-10-20.
        self.audio = audio
        self.render = (rng != "online") if render is None else render
        self.log_path = log_path
        self.timeout = timeout   # seconds a single read may wait before the sim counts as hung
        self.proc = None
        self.done = True
        self._tmp = None
        self._reader = None
        self.extra_frames = 0   # engine frames that ran without a pad read of their own

    def reset(self, initial_pads=None, seed=None):
        """Start a fresh match; returns its first frame (index -123). `initial_pads` is the
        controller state going into the match (neutral by default): frame -123 runs on it.
        seed (frame_seeds only): frame -123's RNG seed."""
        self.close()
        self._tmp = tempfile.TemporaryDirectory(prefix="meleesim_")
        if _WINDOWS:
            to_host_r = from_host_w = None
            fds = "0,1"   # the child's stdin and stdout
        else:
            to_host_r, to_host_w = os.pipe()
            from_host_r, from_host_w = os.pipe()
            fds = f"{to_host_r},{from_host_w}"
        cmd = [str(self.exe), "--iso", self.iso, "--headless", "--fast",
               "--card-dir", os.path.join(self._tmp.name, "card"),
               "--env-template", self.template, "--env-fds", fds]
        if self.seed is not None:
            cmd += ["--env-seed", str(self.seed)]
        if self.rng == "online":
            cmd += ["--env-online-rng"]
        if not self.audio:
            cmd += ["--no-audio"]
        if not self.render:
            cmd += ["--no-render"]
        if self.frame_seeds:
            cmd += ["--env-frame-seeds"]
        if self.log_path:
            cmd += ["--log-file", str(self.log_path)]
        # cwd: the checkout root, where the host finds port/slippi_sys_playback.
        if _WINDOWS:
            self.proc = subprocess.Popen(cmd, cwd=self.exe.parents[3], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
                                         creationflags=subprocess.CREATE_NO_WINDOW)
            self._w = self.proc.stdin
            self._r = self.proc.stdout
            self._reader = _PipeReader(self._r)
        else:
            self.proc = subprocess.Popen(cmd, cwd=self.exe.parents[3], pass_fds=(to_host_r, from_host_w),
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.close(to_host_r)
            os.close(from_host_w)
            self._w = os.fdopen(to_host_w, "wb", buffering=0)
            self._r = os.fdopen(from_host_r, "rb", buffering=0)
            self._reader = None
        self.done = False
        self._w.write(self._seed(seed) + b"".join(p.pack() for p in (initial_pads or [Pad()] * 4)))
        return self._recv()

    def _seed(self, seed):
        if seed is None:
            return b""
        if not self.frame_seeds:
            raise ValueError("a per-frame seed needs MeleeSim(frame_seeds=True)")
        return b"\xff\xffSD" + struct.pack("<I", seed & 0xFFFFFFFF)

    @staticmethod
    def _tech(tech):
        """tech: None, or one choice per port (4 of TECH's keys or 0-4): what each fighter does on
        landing in tumble from now on, whatever it presses (kept until sent again)."""
        if tech is None:
            return b""
        return b"\xff\xffTK" + bytes(TECH.get(t, t) for t in tech)

    def step(self, pads, seed=None, tech=None):
        """Send the pads for the next frame (4 Pads, ports 1-4); returns that frame."""
        self.send(pads, seed, tech)
        return self.recv()

    # step() split in two, so one controller can send to many sims before collecting any: the
    # games then advance in parallel.
    def send(self, pads, seed=None, tech=None):
        if self.done:
            raise RuntimeError("step() after the match ended; call reset()")
        self._w.write(self._seed(seed) + self._tech(tech) + (pads if isinstance(pads, (bytes, bytearray)) else b"".join(p.pack() for p in pads)))

    def recv(self):
        return self._recv()

    def place(self, places, pads, seed=None):
        """Put fighters somewhere, then step with `pads` (coach lab). places: {port (0-3): (x, y,
        facing (+1 right / -1 left), percent)}. Each placed fighter starts the next frame at that
        spot, still and airborne (the game sets it down if it's on the ground), at that percent."""
        body = bytearray(80)
        for port, (x, y, facing, pct) in places.items():
            body[20 * port] = 1
            struct.pack_into("<ffff", body, 20 * port + 4, float(x), float(y), float(facing), float(pct))
        self.send(b"\xff\xffPL" + bytes(body) + (pads if isinstance(pads, (bytes, bytearray)) else b"".join(p.pack() for p in pads)), seed)
        return self.recv()

    def _read(self, n):
        if self._reader is not None:   # Windows
            try:
                buf = self._reader.read(n, self.timeout)
            except TimeoutError:
                raise TimeoutError(f"sim sent nothing for {self.timeout}s (pid {self.proc.pid})") from None
            if len(buf) < n:
                raise EOFError(f"sim process exited (rc={self.proc.poll()})")
            return buf
        buf = bytearray()
        while len(buf) < n:
            if not select.select([self._r], [], [], self.timeout)[0]:
                raise TimeoutError(f"sim sent nothing for {self.timeout}s (pid {self.proc.pid})")
            chunk = self._r.read(n - len(buf))
            if not chunk:
                raise EOFError(f"sim process exited (rc={self.proc.poll()})")
            buf += chunk
        return bytes(buf)

    def _recv(self):
        """The newest finished frame. Normally one per message; when the game ran more than one
        engine frame between pad reads, the earlier ones are kept in self.last_frames and counted
        in self.extra_frames (those frames reused the previous pads)."""
        kind, size = struct.unpack("<II", self._read(8))
        frames = to_frames(parse_events(self._read(size)))
        if kind == KIND_DONE:
            self.done = True
        elif not frames:
            raise RuntimeError("message without a finished frame")
        self.extra_frames += max(0, len(frames) - 1)
        self.last_frames = frames
        return frames[-1] if frames else None

    def close(self):
        if getattr(self, "proc", None) is not None:   # (None also when __init__ raised)
            for f in (getattr(self, "_w", None), getattr(self, "_r", None)):
                try:
                    f and f.close()
                except OSError:
                    pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc = None
        if getattr(self, "_tmp", None) is not None:
            self._tmp.cleanup()
            self._tmp = None
        self.done = True

    def __del__(self):
        self.close()
