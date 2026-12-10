"""Download Drill's models ahead of time, into the same place the server keeps them.

  python prefetch_models.py --home <server home> --list
  python prefetch_models.py --home <server home> --chars FOX,FALCO     (or --chars all)

The server (drill/serve.py) downloads a character's models the first time it needs them
(coach_manifest / policy_dir / sync_coach_values: Hugging Face repo erickfm/MIMIC, files under coach/,
local_dir <home>/models). This does the same downloads up front with progress, so first use doesn't
wait; files already there are only checked. Output, one JSON object per line:
  {"chars": [{"name": "FOX", "bytes": 70956259}, ...]}          (--list)
  {"progress": [done_bytes, total_bytes], "file": "coach/fox/policy/model.pt"}
  {"done": true}
"""
import argparse, json, os, sys, threading, time
from pathlib import Path

REPO = "erickfm/MIMIC"


def emit(**kw):
    print(json.dumps(kw), flush=True)


def listing():
    from huggingface_hub import HfApi
    files = [f for f in HfApi().list_repo_tree(REPO, path_in_repo="coach", recursive=True) if hasattr(f, "size")]
    by = {}
    for f in files:
        parts = f.path.split("/")
        if len(parts) >= 3:
            by.setdefault(parts[1].upper(), []).append((f.path, f.size))
    return by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", required=True)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--chars", default="all")
    a = ap.parse_args()
    local = Path(a.home) / "models"
    by = listing()
    if a.list:
        emit(chars=[dict(name=c, bytes=sum(s for _, s in fs)) for c, fs in sorted(by.items())])
        return
    want = sorted(by) if a.chars == "all" else [c.strip().upper() for c in a.chars.split(",") if c.strip()]
    missing = [c for c in want if c not in by]
    if missing:
        sys.exit(f"no models for {', '.join(missing)}")
    files = [("coach/manifest.json", 0)] + [f for c in want for f in by[c]]
    total = sum(s for _, s in files)
    state = dict(done=0, file=None, stop=False)
    partial_dir = local / ".cache" / "huggingface" / "download"

    def poll():   # bytes of the file being downloaded, from its .incomplete
        while not state["stop"]:
            part = 0
            if partial_dir.is_dir():
                for p in partial_dir.rglob("*.incomplete"):
                    try:
                        part += p.stat().st_size
                    except OSError:
                        pass
            emit(progress=[min(total, state["done"] + part), total], file=state["file"])
            time.sleep(0.5)

    from huggingface_hub import hf_hub_download
    t = threading.Thread(target=poll, daemon=True)
    t.start()
    for path, size in files:
        state["file"] = path
        hf_hub_download(REPO, path, local_dir=str(local))
        state["done"] += size
    state["stop"] = True
    t.join()
    emit(progress=[total, total], file=None)
    emit(done=True)


if __name__ == "__main__":
    main()
