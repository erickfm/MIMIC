#!/usr/bin/env python3
"""Resume an interrupted RL run from its newest checkpoint, then finish it the way `run.py launch` would.

  python3 runs/resume_rl.py <run-name> [reason]

Re-runs run.json's recorded command plus --resume rl/rl_uNNNN.pt (sim_rl.py restores the learner and AdamW state
and continues at NNNN+1), appending to logs/train.log. On success: exports the policy, marks run.json done with
a `resumed` note, plays the h2h vs the BC parent and refreshes the registry. Written 2026-11-21 after a power loss
killed link-S-bc2-hf3k-s1.rl4-lr1e5-u400-s1 at update 122 (log lines past the checkpoint were trimmed by hand,
originals kept as *.pre-resume).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run as R  # noqa: E402

name = sys.argv[1]
rd = R.run_dir(name)
info = R.read_run(name)
if info.get("status") == "done":
    sys.exit(f"{name} is already done")
ckpts = sorted((rd / "rl").glob("rl_u*.pt"))
if not ckpts:
    sys.exit(f"{name} has no rl_u*.pt checkpoint to resume from")
ck = ckpts[-1]
cmd = list(info["cmd"]) + ["--resume", str(ck)]
info.setdefault("resumed", []).append(dict(at=R.now(), from_ckpt=str(ck.relative_to(R.REPO)),
                                           reason=sys.argv[2] if len(sys.argv) > 2 else "power loss 2026-11-21 08:36 PST"))
info["status"] = "running"
R.write_run(name, info)

t0 = time.time()
rc = R.sh(cmd, rd / "logs" / "train.log")
ok = rc == 0
if ok:
    final = sorted((rd / "rl").glob("rl_u*.pt"))[-1]
    R.export_policy(rd, final, R.run_dir(info["parent"]) / "policy")
    info["policy_from"] = str(final.relative_to(R.REPO))
info.update(status="done" if ok else "failed", finished=R.now(),
            resumed_wall_min=round((time.time() - t0) / 60, 1))
R.write_run(name, info)
print(f"{name}: {info['status']} (resumed segment {info['resumed_wall_min']} min)")
if ok:
    R.h2h(name, info["parent"], **R.H2H_DEFAULTS)
R.cmd_registry(None)
sys.exit(0 if ok else 1)
