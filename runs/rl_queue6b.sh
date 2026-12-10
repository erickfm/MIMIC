#!/usr/bin/env bash
# Queue 6b (2026-11-21): continuation of queue 6 (record copy runs/rl_queue6.sh) after a power loss at 08:36 PST
# killed Link at update 122/400. Link resumes from rl_u0120.pt instead of restarting; the rest of queue 6 follows
# unchanged: Link vs rl-v2 (the coach takes it only if it wins >96/192), Yoshi and Zelda on rl-v4, then the
# drift test (Mewtwo, Game & Watch, Young Link at lr 1e-5 x 400 vs BC, rl-v2, rl-v4; coach unchanged).
set -u
cd /home/erick/projects/MIMIC
LOG=runs/night_rl4.log
say() { echo "[$(TZ=America/Los_Angeles date '+%a %-I:%M %p')] $*" >> "$LOG"; }
status() { python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('status',''))" "runs/$1/run.json" 2>/dev/null; }
wins() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['a_wins'])" "runs/$1/eval/h2h_vs_$2_g192_s41.result.json" 2>/dev/null; }
h2h() { [ -n "$(wins $1 $2)" ] || python3 tools/run.py h2h "$1" "$2" >> runs/night_rl4.out 2>&1; say "h2h $1 vs $2: $1 won $(wins $1 $2) of 192"; }
coach() {
  local pid; pid=$(pgrep -f "python3 tools/coach/serve\.py" | head -1)
  if [ -n "$pid" ]; then kill "$pid"; for _ in $(seq 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done; kill -9 "$pid" 2>/dev/null; fi
  mkdir -p ~/.cache/mimic-coach
  for _ in 1 2 3; do
    sleep 3
    setsid nohup python3 tools/coach/serve.py "$@" > ~/.cache/mimic-coach/server.log 2>&1 < /dev/null &
    sleep 8
    grep -q "Coach is running" ~/.cache/mimic-coach/server.log && break
  done
  say "coach restarted ($*): $(tail -1 ~/.cache/mimic-coach/server.log)"
}
value() {   # $1 = coach character, $2 = optional policy dir
  say "value models: $1"
  python3 tools/coach/after_queue.py --chars "$1" ${2:+--policy "$1=$2"} >> runs/night_rl4.out 2>&1
  say "value models done: $(tail -3 runs/night_rl4.out | tr -d '\n')"
  coach --device cpu
}
lowlr() {   # $1 = BC parent; trains lr 1e-5 x 400
  local L=$1.rl4-lr1e5-u400-s1
  if [ "$(status $L)" != done ]; then
    [ -e runs/$L ] && mv runs/$L runs/$L.failed-$(date +%s)
    say "start $L"
    python3 tools/run.py launch recipes/rl-v4.yaml --parent $1 --seed 1 --tag lr1e5-u400 --set lr=1e-5 --set updates=400 >> runs/night_rl4.out 2>&1
    say "$L: $(status $L), won $(wins $L $1) of 192 vs BC"
  fi
}
lowlr_decide() {   # $1 = coach character, $2 = BC parent
  local L=$2.rl4-lr1e5-u400-s1 w
  [ "$(status $L)" = done ] || return
  h2h $L $2.rl2-s1
  w=$(wins $L $2.rl2-s1)
  if [ -n "$w" ] && [ "$w" -gt 96 ]; then say "$1 for the coach: $L ($w of 192 vs rl2)"; value "$1" "runs/$L/policy"
  else say "$1 for the coach: stays on rl-v2 (${w:-?} of 192 vs rl2)"; fi
}

say "queue 6b start (power loss 08:36 killed Link at u122; resuming from rl_u0120.pt)"
LINK=link-S-bc2-hf3k-s1
L=$LINK.rl4-lr1e5-u400-s1
if [ "$(status $L)" != done ]; then
  python3 runs/resume_rl.py $L >> runs/night_rl4.out 2>&1
  say "$L (resumed): $(status $L), won $(wins $L $LINK) of 192 vs BC"
fi
lowlr_decide LINK $LINK

for pair in "YOSHI yoshi-S-bc2-hf3k-s1" "ZELDA zelda-S-bc2-hf3k-s1"; do
  set -- $pair; char=$1; parent=$2; rl=$parent.rl4-s1
  tools/rl_queue.sh recipes/rl-v4.yaml 0 true "$parent"
  say "$(grep -E "(done|FAILED) $rl" runs/rl_queue.gpu0.log | tail -1)"
  [ "$(status $rl)" = done ] && value "$char"
done
for G in mewtwo-S-bc2-hf3k-s1 gameandwatch-S-bc2-hf3k-s1 ylink-S-bc2-hf3k-s1; do
  L=$G.rl4-lr1e5-u400-s1
  lowlr $G
  if [ "$(status $L)" = done ]; then h2h $L $G.rl2-s1; h2h $L $G.rl4-s1; fi
done
coach --device cpu
say "queue 6b finished"
