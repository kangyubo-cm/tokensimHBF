#!/usr/bin/env bash
# Serve a model with vLLM on the validation server, replay one plan, stop.
#
#   run_real.sh <model_dir> <served_name> <plan.jsonl> <out_dir> [extra vllm args...]
#
# Scheduler settings are pinned so TokenSim can be configured identically:
# block size 16, prefix caching on, chunked prefill with an 8192-token budget,
# at most 256 running sequences.
set -euo pipefail
MODEL_DIR=$1; NAME=$2; PLAN=$3; OUT=$4; shift 4
PY=${TOKENSIMHBF_REAL_PYTHON:-python3}
SMI=${TOKENSIMHBF_NVIDIA_SMI:-nvidia-smi}
PORT=${PORT:-8123}
mkdir -p "$OUT"
if [ -e "$OUT/real.jsonl" ]; then
  echo "Refusing to overwrite an existing real.jsonl; select a new output directory." >&2
  exit 2
fi
SERVER= POWER= HEALTH=
cleanup() {
  for pid in "$HEALTH" "$POWER" "$SERVER"; do
    if [ -n "$pid" ]; then kill "$pid" 2>/dev/null || true; fi
  done
  for pid in "$HEALTH" "$POWER" "$SERVER"; do
    if [ -n "$pid" ]; then wait "$pid" 2>/dev/null || true; fi
  done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
# FlashInfer samplers JIT-compile with nvcc/ninja (CUDA 12.8 toolkit vs torch cu130 here);
# greedy decoding does not need them.
export VLLM_USE_FLASHINFER_SAMPLER=0
# Optional process-local workaround; ordinary machines use their installed NVML.
if [ -n "${TOKENSIMHBF_NVML_LIB:-}" ]; then
  export LD_LIBRARY_PATH=$TOKENSIMHBF_NVML_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
fi
"$SMI" --query-gpu=name,driver_version,memory.used,clocks.sm,clocks.max.sm,clocks.mem,temperature.gpu,power.draw \
  --format=csv > "$OUT/gpu_before.csv" 2>&1 || true

"$PY" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_DIR" --served-model-name "$NAME" --port "$PORT" \
  --dtype bfloat16 --block-size 16 --enable-prefix-caching \
  --max-num-batched-tokens 8192 --max-num-seqs 256 --max-model-len 32768 \
  --gpu-memory-utilization 0.90 --seed 0 --enable-prompt-tokens-details \
  "$@" > "$OUT/vllm_server.log" 2>&1 &
SERVER=$!

for _ in $(seq 1 600); do
  if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; then break; fi
  if ! kill -0 $SERVER 2>/dev/null; then echo "vLLM exited"; tail -50 "$OUT/vllm_server.log"; exit 1; fi
  sleep 2
done
curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null
"$PY" "$(dirname "$0")/runtime_evidence.py" --server-log "$OUT/vllm_server.log" \
  --block-size 16 --out "$OUT/runtime_capacity.json"

# Warm-up request (not recorded): first CUDA-graph / JIT work stays out of the run.
"$PY" - <<EOF
import json, urllib.request
body = {"model": "$NAME", "prompt": list(range(1000, 1512)), "max_tokens": 16, "min_tokens": 16, "ignore_eos": True}
req = urllib.request.Request("http://127.0.0.1:$PORT/v1/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
urllib.request.urlopen(req, timeout=600).read()
EOF

# GPU power / utilization / clock samples during the replay (for energy validation).
"$SMI" --query-gpu=timestamp,power.draw,utilization.gpu,utilization.memory,clocks.sm,clocks.mem \
  --format=csv,noheader,nounits -lms 200 > "$OUT/power.csv" 2>/dev/null &
POWER=$!
"$PY" "$(dirname "$0")/measurement_health.py" collect \
  --smi "$SMI" --out "$OUT" --interval 1 \
  > "$OUT/health_monitor.log" 2>&1 &
HEALTH=$!
date +%s.%N > "$OUT/replay_start_epoch.txt"
# A few failed requests (e.g. a dropped stream) must not abort the bookkeeping below.
REPLAY_STATUS=0
"$PY" "$(dirname "$0")/replay_vllm.py" --plan "$PLAN" --url "http://127.0.0.1:$PORT" --model "$NAME" \
  --out "$OUT/real.jsonl" | tee "$OUT/replay_summary.txt" || REPLAY_STATUS=$?
date +%s.%N > "$OUT/replay_end_epoch.txt"
kill $POWER 2>/dev/null || true
wait "$POWER" 2>/dev/null || true
POWER=
kill "$HEALTH" 2>/dev/null || true
wait "$HEALTH" 2>/dev/null || true
HEALTH=
curl -s "http://127.0.0.1:$PORT/metrics" > "$OUT/metrics.txt" || true
"$SMI" --query-gpu=name,driver_version,memory.used,clocks.sm,clocks.max.sm,clocks.mem,temperature.gpu,power.draw \
  --format=csv > "$OUT/gpu_after.csv" 2>&1 || true
"$PY" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)" > "$OUT/versions.txt" 2>/dev/null || true
"$PY" "$(dirname "$0")/measurement_health.py" summarize --run "$OUT"
"$PY" "$(dirname "$0")/check_replay.py" "$PLAN" "$OUT/real.jsonl" || REPLAY_STATUS=2
exit "$REPLAY_STATUS"
