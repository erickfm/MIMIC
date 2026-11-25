#!/usr/bin/env python3
"""Build one all-character dataset from erickfm/mimic-shards-v2, normalized with Fox's mimic_norm.json and
stripped to the fields training reads.

    python3 tools/build_allchar_shards.py --out data/allchar                    # every character below
    python3 tools/build_allchar_shards.py --out data/allchar --chars ylink,ness # a few
    python3 tools/build_allchar_shards.py --out data/allchar --manifest-only    # rewrite the manifest

Each source shard is normalized with its own character's mimic_norm.json. The per-character transforms that
differ (standardize: pos_x/pos_y; normalize: percent/stock/jumps_left; invert_normalize: shield_strength) are
linear, so each column is mapped back to raw and forward with Fox's parameters exactly (up to float32
rounding). The other transforms (tanh_scale, linear_max, log_max) must have identical parameters; the script
refuses a shard whose do not.

Output shards keep only the state keys train.py slices (_HAL_STATE_KEYS) and the targets the loss reads, and
store integer-valued tensors in the smallest lossless dtype (0/1 one-hots as uint8, ids as int16).
shard["orig_dtypes"] records the original dtype of each compacted tensor; StreamingMeleeDataset casts back
on load, so training sees exactly what it saw from the source shards. ~250 bytes/frame instead of ~1,450.

A shard is downloaded, converted, written as {char}_{name} and deleted. Shards already in --out are skipped,
so a killed run resumes. Fox shards already on disk (--fox-local) are read in place, not downloaded.
Zelda is not on mimic-shards-v2; build it from raw replays (tools/build_allchar_zelda.sh) and convert its
local shard dir with --local zelda=DIR.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from mimic.features import numeric_state  # noqa: E402

HF_REPO = "erickfm/mimic-shards-v2"
# Ice Climbers are left out: the encoder has no Nana input and the native sim can't run them.
CHARS = ["fox", "falco", "marth", "sheik", "puff", "cptfalcon", "peach", "samus", "luigi", "pikachu", "dk",
         "doc", "yoshi", "ganondorf", "link", "bowser", "gameandwatch", "mario", "roy", "ness", "ylink",
         "mewtwo"]
STATE_KEYS = ["stage", "self_character", "opp_character", "self_action", "opp_action", "self_numeric",
              "opp_numeric", "self_flags", "opp_flags", "self_controller", "self_port", "opp_port"]
TARGET_KEYS = ["main_x", "main_y", "main_cluster", "l_bin", "r_bin", "c_dir", "btns", "btns_single"]
META_FILES = ["mimic_norm.json", "norm_stats.json", "cat_maps.json", "stick_clusters.json",
              "controller_combos.json"]
NUM_COLS = [c[len("self_"):] for c in numeric_state("self")]        # the 13 numeric columns, shard order
LINEAR = {"standardize", "normalize", "invert_normalize"}


# ---------------------------------------------------------------------------- normalization
def _inverse(x: torch.Tensor, p: dict) -> torch.Tensor:
    t = p["transform"]
    if t == "standardize":
        return x * p["std"] + p["mean"]
    if t == "normalize":
        return (x + 1) / 2 * (p["max"] - p["min"]) + p["min"]
    if t == "invert_normalize":
        return p["max"] - (x + 1) / 2 * (p["max"] - p["min"])
    raise ValueError(t)


def _forward(x: torch.Tensor, p: dict) -> torch.Tensor:
    t = p["transform"]
    if t == "standardize":
        return (x - p["mean"]) / p["std"]
    if t == "normalize":
        return 2 * (x - p["min"]) / (p["max"] - p["min"]) - 1
    if t == "invert_normalize":
        return 2 * (p["max"] - x) / (p["max"] - p["min"]) - 1
    raise ValueError(t)


def renorm_plan(src: dict, dst: dict) -> list:
    """Per numeric column: None (same parameters, keep) or (src_params, dst_params)."""
    plan = []
    for c in NUM_COLS:
        a, b = src[c], dst[c]
        if a["transform"] != b["transform"]:
            raise ValueError(f"{c}: transform {a['transform']} vs {b['transform']}")
        if a["transform"] in LINEAR:
            keys = ("mean", "std") if a["transform"] == "standardize" else ("min", "max")
            same = all(math.isclose(float(a[k]), float(b[k]), rel_tol=0, abs_tol=0) for k in keys)
            plan.append(None if same else (a, b))
        else:
            diff = {k for k in set(a) | set(b) if k not in ("mean", "std", "min", "max") and a.get(k) != b.get(k)}
            if diff:
                raise ValueError(f"{c}: nonlinear transform {a['transform']} differs in {diff}")
            plan.append(None)
    return plan


def renorm(x: torch.Tensor, plan: list) -> torch.Tensor:
    if all(p is None for p in plan):
        return x
    x = x.clone()
    for i, p in enumerate(plan):
        if p is not None:
            x[:, i] = _forward(_inverse(x[:, i].double(), p[0]), p[1]).float()
    return x


# ---------------------------------------------------------------------------- compaction
def compact(t: torch.Tensor):
    """Smallest lossless dtype for an integer-valued tensor, else None."""
    if t.dtype.is_floating_point:
        if not torch.equal(t, t.round()):
            return None
    if t.numel() == 0:
        return None
    lo, hi = int(t.min()), int(t.max())
    for dt in (torch.uint8, torch.int16, torch.int32):
        info = torch.iinfo(dt)
        if info.min <= lo and hi <= info.max:
            return t.to(dt) if t.dtype != dt else None
    return None


def convert_shard(src_path: str, dst_path: str, plan: list) -> dict:
    s = torch.load(src_path, weights_only=True, mmap=True)
    st, tg = s["states"], s["targets"]
    missing = [k for k in STATE_KEYS if k not in st] + [k for k in TARGET_KEYS if k not in tg]
    if missing:
        raise KeyError(f"{src_path}: missing {missing}")
    out_st, out_tg, orig = {}, {}, {}
    for k in STATE_KEYS:
        v = st[k]
        if k in ("self_numeric", "opp_numeric"):
            if v.shape[-1] != len(NUM_COLS):
                raise ValueError(f"{src_path}: {k} has {v.shape[-1]} columns, expected {len(NUM_COLS)}")
            v = renorm(v, plan)
        c = compact(v)
        if c is not None:
            orig[f"states.{k}"] = str(v.dtype).replace("torch.", "")
            v = c
        out_st[k] = v.contiguous().clone()
    for k in TARGET_KEYS:
        v = tg[k]
        c = compact(v) if k not in ("main_x", "main_y") else None
        if c is not None:
            orig[f"targets.{k}"] = str(v.dtype).replace("torch.", "")
            v = c
        out_tg[k] = v.contiguous().clone()
    out = dict(states=out_st, targets=out_tg, offsets=s["offsets"].clone(), n_games=int(s["n_games"]),
               orig_dtypes=orig)
    tmp = dst_path + ".tmp"
    torch.save(out, tmp)
    os.replace(tmp, dst_path)
    return dict(n_games=int(s["n_games"]), n_frames=int(s["offsets"][-1]), bytes=os.path.getsize(dst_path))


# ---------------------------------------------------------------------------- per-shard job
def _one_thread():   # each worker process: one torch thread (by default torch takes every core)
    torch.set_num_threads(1)


def job(char: str, name: str, local_dir: str | None, dl_dir: str, out_dir: str, plan: list) -> dict:
    dst = os.path.join(out_dir, f"{char}_{name}")
    if os.path.exists(dst):
        s = torch.load(dst, weights_only=True, mmap=True)
        return dict(char=char, name=name, skipped=True, n_games=int(s["n_games"]),
                    n_frames=int(s["offsets"][-1]), bytes=os.path.getsize(dst))
    downloaded = None
    if local_dir and os.path.exists(os.path.join(local_dir, name)):
        src = os.path.join(local_dir, name)
    else:
        from huggingface_hub import hf_hub_download
        for attempt in range(5):
            try:
                src = hf_hub_download(HF_REPO, f"{char}/{name}", repo_type="dataset", local_dir=dl_dir)
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 4:
                    raise
                print(f"  {char}/{name}: download failed ({e!r}); retry {attempt + 1}", flush=True)
                time.sleep(30 * (attempt + 1))
        downloaded = src
    try:
        r = convert_shard(src, dst, plan)
    finally:
        if downloaded:
            os.remove(downloaded)
    return dict(char=char, name=name, skipped=False, **r)


def char_meta(char: str, local_dir: str | None, meta_root: Path) -> Path:
    """Directory with this character's tensor_manifest.json + norm files."""
    if local_dir and (Path(local_dir) / "tensor_manifest.json").exists() and char != "fox":
        return Path(local_dir)
    d = meta_root / char
    d.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download
    for f in ["tensor_manifest.json"] + META_FILES:
        if not (d / f).exists():
            p = hf_hub_download(HF_REPO, f"{char}/{f}", repo_type="dataset", local_dir=meta_root.parent / "_dl_meta")
            shutil.copy(p, d / f)
    return d


def write_manifest(out: Path, chars: list) -> dict:
    per = json.loads((out / "_chars.json").read_text()) if (out / "_chars.json").exists() else {}
    tr, va, ntg, nvg, ntf, nvf, done = [], [], 0, 0, 0, 0, {}
    for c in chars:
        if c not in per or not per[c].get("complete"):
            continue
        d = per[c]
        tr += d["train_shards"]
        va += d["val_shards"]
        ntg += d["n_train_games"]; nvg += d["n_val_games"]; ntf += d["n_train_frames"]; nvf += d["n_val_frames"]
        done[c] = {k: d[k] for k in ("n_train_games", "n_val_games", "n_train_frames", "n_val_frames")}
    m = dict(train_shards=tr, val_shards=va, n_train_games=ntg, n_val_games=nvg, n_train_frames=ntf,
             n_val_frames=nvf, val_frac=0.1, seed=42, chars=done,
             note=("All-character master-rank v2 shards from erickfm/mimic-shards-v2 (Zelda built from raw), "
                   "normalized with Fox's mimic_norm.json, stripped to training fields, compact dtypes "
                   "(tools/build_allchar_shards.py). Ice Climbers excluded."))
    (out / "tensor_manifest.json").write_text(json.dumps(m, indent=1))
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/allchar")
    ap.add_argument("--chars", default=",".join(CHARS))
    ap.add_argument("--fox-local", default="data/fox_full_hf/fox", help="Fox shards already on disk")
    ap.add_argument("--local", action="append", default=[], help="CHAR=DIR: convert a local shard dir")
    ap.add_argument("--workers", type=int, default=2, help="worker processes, one CPU thread each")
    ap.add_argument("--limit", type=int, default=0, help="convert at most N shards per character (testing)")
    ap.add_argument("--manifest-only", action="store_true")
    a = ap.parse_args()

    out = (REPO / a.out) if not os.path.isabs(a.out) else Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    chars = [c for c in a.chars.split(",") if c]
    local = {"fox": str(REPO / a.fox_local)}
    for kv in a.local:
        k, v = kv.split("=", 1)
        local[k] = str(REPO / v) if not os.path.isabs(v) else v
    all_chars = CHARS + ["zelda"] + [c for c in local if c not in CHARS + ["zelda"]]
    if a.manifest_only:
        m = write_manifest(out, all_chars)
        print(f"manifest: {len(m['chars'])} characters, {m['n_train_frames']:,} train frames")
        return

    meta_root = out / "_meta"
    dl_dir = str(out / "_dl")
    fox_meta = char_meta("fox", None, meta_root)
    dst_norm = json.loads((fox_meta / "mimic_norm.json").read_text())["features"]
    for f in META_FILES:  # the shared metadata = Fox's
        if not (out / f).exists():
            shutil.copy(fox_meta / f, out / f)
    for c in chars:
        meta = char_meta(c, local.get(c), meta_root)
        src_norm = json.loads((meta / "mimic_norm.json").read_text())["features"]
        plan = renorm_plan(src_norm, dst_norm)
        man = json.loads((meta / "tensor_manifest.json").read_text())
        names = [("train", n) for n in man["train_shards"]] + [("val", n) for n in man["val_shards"]]
        if a.limit:
            names = names[:a.limit]
        changed = [NUM_COLS[i] for i, p in enumerate(plan) if p is not None]
        print(f"[{time.strftime('%H:%M:%S')}] {c}: {len(names)} shards; renormalized columns: "
              f"{changed or 'none'}", flush=True)
        res, t0 = {}, time.time()
        with ProcessPoolExecutor(a.workers, initializer=_one_thread) as ex:
            futs = {ex.submit(job, c, n, local.get(c), dl_dir, str(out), plan): (split, n) for split, n in names}
            for i, f in enumerate(as_completed(futs), 1):
                split, n = futs[f]
                r = f.result()
                res[n] = (split, r)
                if i % 10 == 0 or i == len(names):
                    gb = sum(x[1]["bytes"] for x in res.values()) / 1e9
                    print(f"  {c}: {i}/{len(names)} shards, {gb:.1f} GB written, "
                          f"{(time.time() - t0) / 60:.1f} min", flush=True)
        d = dict(train_shards=[f"{c}_{n}" for s, n in names if s == "train"],
                 val_shards=[f"{c}_{n}" for s, n in names if s == "val"],
                 n_train_games=sum(r["n_games"] for s, r in res.values() if s == "train"),
                 n_val_games=sum(r["n_games"] for s, r in res.values() if s == "val"),
                 n_train_frames=sum(r["n_frames"] for s, r in res.values() if s == "train"),
                 n_val_frames=sum(r["n_frames"] for s, r in res.values() if s == "val"),
                 bytes=sum(r["bytes"] for _, r in res.values()),
                 renormalized=changed, complete=not a.limit)
        per = json.loads((out / "_chars.json").read_text()) if (out / "_chars.json").exists() else {}
        per[c] = d   # re-read first: another invocation (e.g. Zelda's) may have added a character
        (out / "_chars.json").write_text(json.dumps(per, indent=1))
        m = write_manifest(out, all_chars)
        print(f"[{time.strftime('%H:%M:%S')}] {c} done: {d['n_train_games']:,} train games, "
              f"{d['n_train_frames']:,} frames, {d['bytes'] / 1e9:.1f} GB; manifest now "
              f"{len(m['chars'])} characters", flush=True)


if __name__ == "__main__":
    main()
