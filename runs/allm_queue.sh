#!/usr/bin/env bash
# All-character M (2026-11-25): wait for data/allchar, then BC (bc-M-all-v1, 280k steps), RL (rl-v4 at lr 1e-5 x 400,
# a random matchup per episode), then per-character h2hs: the RL model vs each character's coach model (in that
# character's ditto), vs fox-master as Fox, and the BC model vs each coach model.
#   setsid nohup bash runs/allm_queue.sh WAIT_PID > runs/allm_queue.nohup 2>&1 &
set -u
cd /home/erick/projects/MIMIC
LOG=runs/allm_queue.log
say() { echo "[$(TZ=America/Los_Angeles date '+%a %-I:%M %p')] $*" >> "$LOG"; }
status() { python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('status',''))" "runs/$1/run.json" 2>/dev/null; }

WAIT_PID=${1:-}
if [ -n "$WAIT_PID" ]; then
  say "waiting for the data build (pid $WAIT_PID)"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
# Zelda was converted by a separate invocation; make sure both it and the manifest are complete
CUDA_VISIBLE_DEVICES= python3 tools/build_allchar_shards.py --out data/allchar --chars zelda \
  --local zelda=data/allchar_raw/zelda/shards --workers 4 >> data/allchar/build.log 2>&1
n=$(python3 -c "import json;print(len(json.load(open('data/allchar/tensor_manifest.json'))['chars']))")
if [ "$n" != 23 ]; then say "data/allchar has $n characters, expected 23; stopping"; exit 1; fi
SHA=$(sha1sum data/allchar/tensor_manifest.json | cut -d' ' -f1)
python3 - "$SHA" <<'EOF'
import json, sys
m = json.load(open("data/allchar/tensor_manifest.json"))
sha = sys.argv[1]
txt = open("recipes/datasets.yaml").read()
if "\nallchar:" not in txt:
    txt += (f"allchar:\n  note: >-\n    All-character master-rank v2 shards (tools/build_allchar_shards.py): 23 characters (no Ice Climbers),"
            f"\n    {m['n_train_games']:,} train / {m['n_val_games']:,} val games, {m['n_train_frames'] / 1e6:,.0f}M train frames;"
            f"\n    every character normalized with Fox's mimic_norm.json, stripped to training fields, compact dtypes."
            f"\n    Zelda built from raw (tools/build_allchar_zelda.sh, master-rank filtered: 311 games).\n"
            f"  manifest_sha1: {sha}\n  paths: [data/allchar]\n")
    open("recipes/datasets.yaml", "w").write(txt)
EOF
say "data ready: $n characters, manifest $SHA"

BC=all-M-bcall1-s1
if [ "$(status $BC)" != done ]; then
  say "start $BC"
  python3 tools/run.py launch recipes/bc-M-all-v1.yaml --char all --seed 1 >> runs/allm_queue.out 2>&1
  say "$BC: $(status $BC)"
  [ "$(status $BC)" = done ] || exit 1
fi

RL=$BC.rl4-lr1e5-u400-s1
if [ "$(status $RL)" != done ]; then
  say "start $RL"
  python3 tools/run.py launch recipes/rl-v4.yaml --parent $BC --seed 1 --tag lr1e5-u400 \
    --set lr=1e-5 --set updates=400 >> runs/allm_queue.out 2>&1
  say "$RL: $(status $RL)"
  [ "$(status $RL)" = done ] || exit 1
fi

h2h() {   # $1 = A (all-character run), $2 = B, $3 = character (run-name form)
  local f="runs/$1/eval/h2h_$(python3 -c "import sys;sys.path.insert(0,'tools');import run;print(run.CHARS[sys.argv[1]].lower())" $3)_vs_$2_g192_s41.result.json"
  [ -f "$f" ] || python3 tools/run.py h2h "$1" "$2" --char "$3" >> runs/allm_queue.out 2>&1
  say "h2h $3: $1 vs $2: $(python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print(f\"{d['a_wins']}-{d['b_wins']}\")" "$f" 2>/dev/null || echo FAILED)"
}
COACH=$(python3 -c "
import json
for v in json.load(open('tools/coach/policies.json')).values():
    run = v.split('/')[1]; print(run, run.split('-')[0])")
echo "$COACH" | while read -r B C; do h2h $RL "$B" "$C"; done
h2h $RL fox-M-bc2-mlr01-s1.rl3-lr2e5-u200-s1 fox
echo "$COACH" | while read -r B C; do h2h $BC "$B" "$C"; done
say "queue finished"
