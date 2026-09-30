#!/bin/bash
set -euo pipefail
ROOT=/home/kyb/HBFidea/m5_formal_accel_v1
REPO=$ROOT/repo
PY=/home/kyb/HBFidea/envs/hbf_arch_v1_cpu310/bin/python
first=$ROOT/results/formal_a1_tracea_accel/status.json
while true; do
  if [ -f "$first" ]; then
    state=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("state",""))' "$first" 2>/dev/null || true)
    [ "$state" = succeeded ] && break
    [ "$state" = failed ] && exit 2
  fi
  sleep 30
done
# A1 thinking is already running on local WSL (full official trace, exact DP2).
# Do not duplicate that logical case on node04.
for name in traceb coder; do
  casef=$ROOT/cases/static-p1-m5-a1-${name}-b200-off-q4-m5dp2native-v1.json
  out=$ROOT/results/formal_a1_${name}_accel
  log=$ROOT/logs/formal_a1_${name}_accel.log
  [ ! -e "$out" ] || continue
  cd "$REPO"
  env PYTHONPATH="$REPO" taskset -c 22,25 "$PY" -m research.hbf_campaign.static_p1.run --case "$casef" --output "$out" --repo "$REPO" > "$log" 2>&1
  "$PY" -c 'import json,sys; x=json.load(open(sys.argv[1])); sys.exit(0 if x.get("state")=="succeeded" else 1)' "$out/status.json"
done
