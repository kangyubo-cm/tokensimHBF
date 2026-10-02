"""Canonical dtype names, storage sizes, and compute-pipeline mapping.

Every operator table and analytical model uses the canonical names defined here
so that ``bf16``, ``bfloat16`` and ``half`` all resolve to the same key.
"""

from __future__ import annotations

from TokenSim.errors import ConfigurationError

# Canonical dtype names used throughout the operator tables.
_DTYPE_ALIASES = {
    "fp32": "fp32",
    "float32": "fp32",
    "float": "fp32",
    "tf32": "tf32",
    "fp16": "fp16",
    "float16": "fp16",
    "half": "fp16",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp8": "fp8",
    "fp8_e4m3": "fp8",
    "float8": "fp8",
    "fp8_block": "fp8_block",
    "int8": "int8",
    "int32": "int32",  # storage-only expert shape metadata
    "int64": "int64",  # storage-only lookup tables, not a GEMM compute dtype
    "int8_wo": "int8_wo",
    "int8_sq": "int8_sq",
    "sq": "int8_sq",
    "int4": "int4",
    "int4_wo": "int4_wo",
    "nvfp4": "nvfp4",
    "fp4": "nvfp4",
    # E2M1 packed FP4 weights with FP8 activations: use the FP8 throughput
    # ceiling unless a measured W4A8 kernel is supplied.
    "nvfp4_a8": "nvfp4_a8",
    # Keep the same packed FP4 checkpoint bytes while dequantizing weight
    # fragments for 16-bit tensor-core math on GPUs without native FP4.
    "nvfp4_wo": "nvfp4_wo",
    # 4-bit weights with fp8 activations (TRT-LLM w4a8 AWQ / FP8 kernels).
    "int4_a8": "int4_a8",
    "w4a8": "int4_a8",
    "w4afp8": "int4_a8",
    "w4a8_awq": "int4_a8",
    # OCP MX block-scaled 4-bit weights: fp8 activations (Blackwell tensor
    # cores) or 16-bit activations (weight-only dequantization, Hopper).
    "mxfp4": "mxfp4",
    "w4a8_mxfp4_mxfp8": "mxfp4",
    "w4a8_mxfp4_fp8": "mxfp4",
    "mxfp4_wo": "mxfp4_wo",
    "w4a16_mxfp4": "mxfp4_wo",
}

# Bytes per element for the *storage* dtype (weights or activations).
_DTYPE_BYTES = {
    "fp32": 4.0,
    "tf32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "fp8_block": 1.0,
    "int8": 1.0,
    "int32": 4.0,
    "int64": 8.0,
    "int8_wo": 1.0,
    "int8_sq": 1.0,
    "int4": 0.5,
    "int4_wo": 0.5,
    "nvfp4": 0.5,
    "nvfp4_a8": 0.5,
    "nvfp4_wo": 0.5,
    "int4_a8": 0.5,
    "mxfp4": 0.5,
    "mxfp4_wo": 0.5,
}

# Which peak-compute entry a storage dtype executes on. Weight-only quantized
# GEMMs dequantize fragments for a 16-bit tensor pipe; the FP4 Hopper path
# uses BF16 activations while the existing INT4 path uses the FP16 peak.
_COMPUTE_DTYPE = {
    "fp32": "fp32",
    "tf32": "tf32",
    "fp16": "fp16",
    "bf16": "bf16",
    "fp8": "fp8",
    "fp8_block": "fp8",
    "int8": "int8",
    "int8_sq": "int8",
    "int8_wo": "fp16",
    "int4": "int4",
    "int4_wo": "fp16",
    "nvfp4": "nvfp4",
    "nvfp4_a8": "fp8",
    "nvfp4_wo": "bf16",
    "int4_a8": "fp8",
    "mxfp4": "nvfp4",
    "mxfp4_wo": "fp16",
}

# When a device has no peak entry for a compute pipe, try these pipes in order.
# fp16/bf16 share tensor cores everywhere; 4-bit pipes fall back to fp8 (the
# activation precision) and int4 to int8. fp8 itself has no fallback because a
# device without fp8 tensor cores cannot run fp8 GEMMs at all.
COMPUTE_PIPE_FALLBACKS = {
    "bf16": ("fp16",),
    "fp16": ("bf16",),
    "tf32": ("fp32",),
    "nvfp4": ("fp8", "fp16", "bf16"),
    "int4": ("int8", "fp16", "bf16"),
}


def normalize_dtype(dtype: str) -> str:
    key = str(dtype).strip().lower()
    try:
        return _DTYPE_ALIASES[key]
    except KeyError as exc:
        raise ConfigurationError(f"unsupported dtype {dtype!r}") from exc


def dtype_bytes(dtype: str) -> float:
    return _DTYPE_BYTES[normalize_dtype(dtype)]


def compute_dtype(dtype: str) -> str:
    canonical = normalize_dtype(dtype)
    try:
        return _COMPUTE_DTYPE[canonical]
    except KeyError as exc:
        raise ConfigurationError(f"storage dtype {canonical!r} has no compute pipeline") from exc
