#!/usr/bin/env bash
# Run every plan in plans/ against vLLM, one after another (the GPU is exclusive).
#   run_all_real.sh <model_dir> <served_name> <out_root> [plan ...]
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
MODEL_DIR=$1; NAME=$2; OUT_ROOT=$3; shift 3
PLANS=("$@")
[ ${#PLANS[@]} -eq 0 ] && PLANS=("$HERE"/plans/*.jsonl)
FAILURES=0
PY=${TOKENSIMHBF_REAL_PYTHON:-python3}
for plan in "${PLANS[@]}"; do
  tag=$(basename "$plan" .jsonl)
  out="$OUT_ROOT/$tag"
  if [ -f "$out/real.jsonl" ]; then
    if "$PY" "$HERE/check_replay.py" "$plan" "$out/real.jsonl"; then
      echo "[reuse complete] $tag"
    else
      echo "[incomplete existing run] $tag; retained unchanged; use a new output root to repeat"
      FAILURES=$((FAILURES + 1))
    fi
    continue
  fi
  echo "[run] $tag $(date +%T)"
  if ! bash "$HERE/run_real.sh" "$MODEL_DIR" "$NAME" "$plan" "$out"; then
    echo "[fail] $tag"
    FAILURES=$((FAILURES + 1))
  fi
done
echo "Finished; failed or incomplete runs: $FAILURES"
[ "$FAILURES" -eq 0 ]
