#!/usr/bin/env bash
# Queue 7 (2026-11-23): the lr 1e-5 x 400 runs queue 6b didn't finish (owner stopped it 2026-11-21 8:03 PM).
#   Game & Watch: new run from BC (coach is on rl-v2; rl-v4 lost to rl-v2 86/192, rl-v4 u400 84/192).
#   Mewtwo: resume from rl_u0075.pt (stopped at u79; log trimmed to u75, original kept as train.log.pre-resume).
#   Young Link: new run from BC.
# Each run plays h2h vs its BC parent, rl-v2 and rl-v4. The coach switches to it only if it wins >96/192 against
# the policy the coach uses now (G&W: rl-v2; Mewtwo, Young Link: rl-v4), then the value model is retrained.
set -u
cd /home/erick/projects/MIMIC
source <(sed -n '/^LOG=/,/^}$/p' runs/rl_queue6b.sh)          # LOG, say, status, wins, h2h
source <(sed -n '/^coach() {/,/^}$/p;/^value() {/,/^}$/p;/^lowlr() {/,/^}$/p' runs/rl_queue6b.sh)
decide() {   # $1 = coach character, $2 = BC parent, $3 = run the coach uses now
  local L=$2.rl4-lr1e5-u400-s1 w
  [ "$(status $L)" = done ] || { say "$1: $L not done ($(status $L)); coach unchanged"; return; }
  h2h $L $2.rl2-s1; h2h $L $2.rl4-s1
  w=$(wins $L $3)
  if [ -n "$w" ] && [ "$w" -gt 96 ]; then say "$1 for the coach: $L ($w of 192 vs $3)"; value "$1" "runs/$L/policy"
  else say "$1 for the coach: stays on $3 ($L won ${w:-?} of 192 vs it)"; fi
}

say "queue 7 start (G&W, Mewtwo resume from u75, Young Link at lr 1e-5 x 400)"
G=gameandwatch-S-bc2-hf3k-s1; lowlr $G; decide GAMEANDWATCH $G $G.rl2-s1

M=mewtwo-S-bc2-hf3k-s1; L=$M.rl4-lr1e5-u400-s1
if [ "$(status $L)" != done ]; then
  say "resume $L from $(ls runs/$L/rl/rl_u*.pt | tail -1 | xargs basename)"
  python3 runs/resume_rl.py $L "stopped by owner 2026-11-21 8:03 PM at u79; resumed in queue 7" >> runs/night_rl4.out 2>&1
  say "$L (resumed): $(status $L), won $(wins $L $M) of 192 vs BC"
fi
decide MEWTWO $M $M.rl4-s1

Y=ylink-S-bc2-hf3k-s1; lowlr $Y; decide YLINK $Y $Y.rl4-s1
coach --device cpu
say "queue 7 finished"
