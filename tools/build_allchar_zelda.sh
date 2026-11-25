#!/usr/bin/env bash
# Zelda for the all-character dataset (tools/build_allchar_shards.py). Zelda is not on erickfm/mimic-shards-v2,
# so build her master-rank v2 shards from the 18 master-* ranked archives, normalized directly with Fox's
# mimic_norm.json (same steps as tools/run_pod_chars.sh, which built zelda-hf with Zelda's own norm), then
# convert them into data/allchar. CPU only.
#   bash tools/build_allchar_zelda.sh [WORKERS] [PID of a running build_allchar_shards.py to wait for]
set -euo pipefail
cd "$(dirname "$0")/.."
W=${1:-12}
ROOT=data/allchar_raw/zelda
TARS=$ROOT/_tars; SLP=$ROOT/slp; MASTER=$ROOT/master; SHARDS=$ROOT/shards
mkdir -p "$TARS" "$SLP" "$MASTER" "$SHARDS"
log() { echo "[$(date '+%H:%M:%S')] $*"; }

if [[ ! -f $SHARDS/tensor_manifest.json ]]; then
  log "download master-* ZELDA archives"
  # all patterns after ONE --include (repeated flags overwrite each other)
  hf download erickfm/melee-ranked-replays --repo-type dataset \
    --include "ZELDA/ZELDA_master-master_*.tar.gz" "ZELDA/ZELDA_master-diamond_*.tar.gz" \
              "ZELDA/ZELDA_master-platinum_*.tar.gz" \
    --local-dir "$TARS"
  n=$(ls "$TARS"/ZELDA/ZELDA_master-*.tar.gz | wc -l); log "$n archives"
  [[ $n -eq 18 ]] || { log "expected 18 archives, got $n"; exit 1; }
  for t in "$TARS"/ZELDA/ZELDA_master-*.tar.gz; do tar -xzf "$t" -C "$SLP/"; done
  log "extracted $(find "$SLP" -maxdepth 1 -name '*.slp' | wc -l) .slp; master-rank filter"
  python3 tools/filter_masterchar.py --char ZELDA "$SLP" --out "$ROOT/master_keep.txt" --workers "$W"
  xargs -a "$ROOT/master_keep.txt" -I{} mv {} "$MASTER/"
  log "$(find "$MASTER" -maxdepth 1 -name '*.slp' | wc -l) master Zelda games"
  # shared metadata = Fox's (the all-character norm)
  for f in mimic_norm.json norm_stats.json cat_maps.json stick_clusters.json controller_combos.json; do
    cp data/allchar/$f "$SHARDS/"
  done
  log "slp_to_shards (Fox norm)"
  nice -n 10 python3 tools/slp_to_shards.py --slp-dir "$MASTER" --meta-dir "$SHARDS" \
    --mimic-norm "$SHARDS/mimic_norm.json" --character 19 --staging-dir "$SHARDS" \
    --repo erickfm/mimic-zelda-v2 --no-upload --keep-staging \
    --shard-gb 0.8 --val-frac 0.1 --seed 42 --workers "$W"
  [[ -f $SHARDS/tensor_manifest.json ]] || { log "no tensor_manifest.json"; exit 1; }
  rm -rf "$SLP" "$MASTER" "$TARS"
fi
WAIT_PID=${2:-}   # the main build_allchar_shards.py run: it rewrites _chars.json from memory, so convert after it
if [[ -n $WAIT_PID ]]; then log "waiting for pid $WAIT_PID"; while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done; fi
log "convert into data/allchar"
CUDA_VISIBLE_DEVICES= python3 tools/build_allchar_shards.py --out data/allchar --chars zelda \
  --local zelda=$SHARDS --workers 4
log "done"
