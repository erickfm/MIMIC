#!/usr/bin/env bash
# Start Drill (if it isn't running) and open it in the browser.
cd "$(dirname "$0")/.."
URL=http://localhost:8765
# the data folder keeps its old name so existing installs keep their reviews and models
DATA="${COACH_HOME:-${DRILL_HOME:-$HOME/.cache/mimic-coach}}"
if ! curl -s -o /dev/null "$URL/api/status"; then
  mkdir -p "$DATA"
  nohup python3 drill/serve.py > "$DATA/server.log" 2>&1 &
  for _ in $(seq 60); do curl -s -o /dev/null "$URL/api/status" && break; sleep 0.5; done
fi
xdg-open "$URL" >/dev/null 2>&1 || echo "Open $URL"
