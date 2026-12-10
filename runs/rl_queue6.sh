#!/usr/bin/env bash
# RECORD COPY ONLY - do not re-run. Recovered 2026-11-21 from the MIMIC session transcript after a power loss
# wiped /tmp (the original lived in that session's scratchpad). Re-running it would move the interrupted Link run
# aside as .failed-* and retrain it from zero; the continuation is runs/rl_queue6b.sh.
#
# Replaces queue 4's remaining list and queue 5 (owner, 2026-11-20): RL drift from BC tracks dataset size,
# so the small-data characters train at lr 1e-5 x 400 instead of rl-v4's 2e-5 x 200.
#  1) Peach (rl-v4, already training under queue 4's rl_queue.sh): value model when it finishes.
#  2) Samus, Yoshi, Zelda: rl-v4. Roy, Ness, Link: lr 1e-5 x 400, then rl-v2 head to head; the coach takes
#     the new model only if it beats rl-v2 (otherwise stays on rl-v2, whose value model already exists).
#  3) The drift test (was queue 5): Mewtwo, Game & Watch, Young Link at lr 1e-5 x 400 vs BC, rl-v2, rl-v4;
#     the coach's models are not changed for these.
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
while kill -0 3025737 2>/dev/null; do sleep 30; done   # queue 4's rl_queue.sh for Peach
say "queue 6 start (replaces queue 4's remaining list and queue 5)"
say "$(grep -E "(done|FAILED) peach-S-bc2-hf11k-s1.rl4-s1" runs/rl_queue.gpu0.log | tail -1)"
[ "$(status peach-S-bc2-hf11k-s1.rl4-s1)" = done ] && value PEACH
while read -r char parent mode; do
  if [ "$mode" = rl4 ]; then
    rl=$parent.rl4-s1
    tools/rl_queue.sh recipes/rl-v4.yaml 0 true "$parent"
    say "$(grep -E "(done|FAILED) $rl" runs/rl_queue.gpu0.log | tail -1)"
    [ "$(status $rl)" = done ] && value "$char"
  else
    L=$parent.rl4-lr1e5-u400-s1
    lowlr "$parent"
    if [ "$(status $L)" = done ]; then
      h2h $L $parent.rl2-s1
      w=$(wins $L $parent.rl2-s1)
      if [ -n "$w" ] && [ "$w" -gt 96 ]; then say "$char for the coach: $L ($w of 192 vs rl2)"; value "$char" "runs/$L/policy"
      else say "$char for the coach: stays on rl-v2 (${w:-?} of 192 vs rl2)"; fi
    fi
  fi
done <<LIST
SAMUS samus-S-bc2-hf9k-s1 rl4
ROY roy-S-bc2-hf3k-s1 lowlr
NESS ness-S-bc2-hf3k-s1 lowlr
LINK link-S-bc2-hf3k-s1 lowlr
YOSHI yoshi-S-bc2-hf3k-s1 rl4
ZELDA zelda-S-bc2-hf3k-s1 rl4
LIST
for G in mewtwo-S-bc2-hf3k-s1 gameandwatch-S-bc2-hf3k-s1 ylink-S-bc2-hf3k-s1; do
  L=$G.rl4-lr1e5-u400-s1
  lowlr $G
  if [ "$(status $L)" = done ]; then h2h $L $G.rl2-s1; h2h $L $G.rl4-s1; fi
done
coach
say "queue 6 finished"
