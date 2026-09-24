#!/usr/bin/env bash
# GPU-exclusive pipeline on the validation server: real vLLM replays, then operator collection.
set -uo pipefail
B=/mnt/n0n1/kyb
HERE=$B/work/realhw
MODEL=$B/models/Qwen3-8B
export LD_LIBRARY_PATH=$B/nvidia580173/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TOKENSIMHBF_REAL_PYTHON=$B/envs/vllm024/bin/python
export TOKENSIMHBF_NVIDIA_SMI=$B/nvidia580173/lib/nvidia-smi
export TOKENSIMHBF_NVML_LIB=$B/nvidia580173/lib
PLANS=(
  sharegpt_n300_r4 sharegpt_n300_r10 azure_conv_s600_n400_x2 azure_code_s600_n300_x4
  traceA_s600_n400_x8 traceA_s600_n400_x4 traceB_s600_n800_x8 coder_s600_n300_x12 thinking_s600_n150_x4
  azure_conv_s600_n400_x1
)
ARGS=()
for p in "${PLANS[@]}"; do ARGS+=("$HERE/plans/$p.jsonl"); done
bash "$HERE/run_all_real.sh" "$MODEL" qwen3-8b "$B/runs/qwen3-8b" "${ARGS[@]}" || exit $?
echo "REAL_DONE $(date +%T)"

# Operator tables for Qwen3-8B shapes on this GPU (AIConfigurator collector, vLLM kernels).
RUN_DIR=$B/collect/rtx_a6000/vllm
mkdir -p "$RUN_DIR"
cd "$RUN_DIR"
"$B/nvidia580173/lib/nvidia-smi" --query-gpu=name,driver_version,persistence_mode,clocks.sm,clocks.max.sm,clocks.mem --format=csv > "$RUN_DIR.env.txt" 2>&1 || true
HF_ENDPOINT=https://hf-mirror.com HF_HOME=$B/cache/hf VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH=$B/work/aiconfigurator \
  "$B/envs/vllm024/bin/python" "$B/work/aiconfigurator/collector/collect.py" \
  --backend vllm --model-path Qwen/Qwen3-8B --sm 86 --ops gemm attention_context attention_generation --resume
echo "COLLECT_DONE $(date +%T)"
