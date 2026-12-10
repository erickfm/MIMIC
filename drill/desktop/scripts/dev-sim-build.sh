#!/usr/bin/env bash
# Development stand-in for the sim build command, to exercise the app's side of the contract
# (src/simbuild.js) without building anything: it checks the ISO, prints a log with progress in both
# accepted forms, writes <out>/sim.json pointing at an existing sim (DRILL_DEV_SIM_EXE, default the
# repo's Linux build) and ends with a SIM_EXE= line, like tools/build_native_sim_windows.ps1.
#   DRILL_SIM_BUILD='["bash","<path>/dev-sim-build.sh"]'    (DRILL_DEV_SIM_FAIL=1 makes it fail)
set -euo pipefail
ISO="" OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --iso) ISO="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 1 ;;
  esac
done
[ -n "$ISO" ] && [ -n "$OUT" ] || { echo "need --iso and --out" >&2; exit 1; }
[ "$(head -c 6 "$ISO")" = "GALE01" ] || { echo "not an NTSC Melee ISO: $ISO" >&2; exit 2; }
EXE="${DRILL_DEV_SIM_EXE:-$(cd "$(dirname "$0")/../../.." && pwd)/sim/melee-unlocked/build-linux/port/linux/melee_linux}"
echo "iso: $ISO"
echo "out: $OUT"
echo "DRILL-PROGRESS 1 starting"
for i in 1 2 3 4 5; do
  echo "[$i/5] pretending to build (step $i)"
  for j in 1 2; do echo "    compiling part $j of step $i"; sleep 0.3; done
done
if [ "${DRILL_DEV_SIM_FAIL:-0}" = 1 ]; then echo "error: failing on purpose (DRILL_DEV_SIM_FAIL=1)" >&2; exit 5; fi
[ -x "$EXE" ] || { echo "no sim at $EXE" >&2; exit 5; }
mkdir -p "$OUT"
printf '{"exe": "%s", "built": "dev"}\n' "$EXE" > "$OUT/sim.json"
echo "SIM_EXE=$EXE"
