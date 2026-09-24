"""Fixed-seed simulation cases used for differential validation.

Each case is a list of benchmark.py arguments relative to the repository root.
``TRACE`` points at the Qwen Bailian traceA file checked out as the hbf
submodule; cases that need it are skipped when it is absent.
"""
from pathlib import Path

HBFIDEA = Path(__file__).resolve().parents[1]
TRACE_DIR = HBFIDEA / "tokensim-hbf" / "qwen-bailian-usagetraces-anon"
TRACE_A = TRACE_DIR / "qwen_traceA_blksz_16.jsonl"

COMMON = ["--batching", "paged-attn", "--block_size", "16", "--random_seed", "0", "--verbose", "none"]

# Cases runnable on upstream main and on the generalized hbf branch (same CLI and data).
MAIN_CASES = {
    "synthetic_a100_llama7b": COMMON + [
        "--request_count", "100", "--prefill_mean_len", "128", "--decode_mean_len", "128",
        "--cluster", "data/clusters/1_a100/h1.json", "--model", "data/psla/llama-7b.json", "--qps", "50",
    ],
    "jsonpairs_a100_llama7b": COMMON + [
        "--request_count", "20", "--cluster", "data/clusters/1_a100/h1.json",
        "--dataset_path", "dataset/example.json", "--workload_type", "json_pairs",
        "--qps", "50", "--max_parallem_sum", "100", "--model", "data/psla/llama-7b.json",
    ],
    "moe_toy_tp2_dp4": COMMON + [
        "--request_count", "8", "--prefill_mean_len", "32", "--prefill_range_len", "0",
        "--decode_mean_len", "4", "--decode_range_len", "0",
        "--cluster", "data/clusters/8_a100/moe_tp2_dp4.json", "--model", "data/psla/moe-toy.json", "--qps", "10",
    ],
    "mooncake_ssd_reuse": COMMON + [
        "--request_count", "4", "--cluster", "data/clusters/1_a100/h1.json",
        "--kv_transfer_config", "data/kv_transfer/mooncake_store_standalone_ssd.json",
        "--dataset_path", "dataset/mooncake_reuse.json", "--workload_type", "json_pairs",
        "--model", "data/psla/llama-7b.json", "--qps", "50",
    ],
    "qwen_jsonl_prefix_a100": COMMON + [
        "--cluster", "data/clusters/1_a100/h1.json", "--dataset_path", "dataset/qwen_example.jsonl",
        "--workload_type", "qwen_jsonl", "--model", "data/psla/llama-7b.json", "--qps", "10",
    ],
    "traceA_llama3_70b_h100_tp8": COMMON + [
        "--request_count", "300", "--workload_type", "qwen_jsonl", "--dataset_path", str(TRACE_A),
        "--cluster", "data/clusters/8_h100/tp8.json", "--model", "data/psla/llama-3-70b.json", "--qps", "1",
    ],
    "traceA_llama3_70b_b200_tp8_analytical": COMMON + [
        "--request_count", "300", "--workload_type", "qwen_jsonl", "--dataset_path", str(TRACE_A),
        "--cluster", "data/clusters/8_b200/tp8.json", "--model", "data/psla/llama-3-70b.json", "--qps", "1",
        "--latency_backend", "analytical",
    ],
    "traceA_mixtral_h100_ep8": COMMON + [
        "--request_count", "200", "--workload_type", "qwen_jsonl", "--dataset_path", str(TRACE_A),
        "--cluster", "data/clusters/8_h100/moe_ep8_deepep.json", "--model", "data/psla/mixtral-8x7b.json",
        "--qps", "1",
    ],
}

# Cases runnable on the original hbf snapshot (TransformerRoofline data names).
HBF_CASES = {
    "hbf_readme_qwen3_32b_h100_hbf1": COMMON + [
        "--request_count", "20", "--prefill_mean_len", "512", "--decode_mean_len", "32",
        "--cluster", "data/clusters/8_h100/h8.json",
        "--kv_transfer_config", "data/kv_transfer/mooncake_store_h100_hbf1.json",
        "--model", "data/psla/qwen3-32b.json", "--tensor_parallel_size", "8", "--qps", "10",
    ],
    "hbf_traceA_qwen3_32b_h100_hbf1": COMMON + [
        "--request_count", "300", "--workload_type", "qwen_jsonl", "--dataset_path", str(TRACE_A),
        "--cluster", "data/clusters/8_h100/h8.json",
        "--kv_transfer_config", "data/kv_transfer/mooncake_store_h100_hbf1.json",
        "--model", "data/psla/qwen3-32b.json", "--tensor_parallel_size", "8", "--qps", "1",
    ],
    "hbf_traceA_qwen3_32b_h100_ssd_hbf1": COMMON + [
        "--request_count", "300", "--workload_type", "qwen_jsonl", "--dataset_path", str(TRACE_A),
        "--cluster", "data/clusters/8_h100/h8.json",
        "--kv_transfer_config", "data/kv_transfer/mooncake_store_h100_ssd_hbf1.json",
        "--model", "data/psla/qwen3-32b.json", "--tensor_parallel_size", "8", "--qps", "1",
    ],
}

# The HBF_CASES above expressed with the generalized configuration: the
# accelerator memory comes from a derived device (cluster hardware_overrides)
# and the connector files carry only the offload tier.
GENERIC_HBF_CASES = {
    "hbf_readme_qwen3_32b_h100_hbf1": COMMON + [
        "--request_count", "20", "--prefill_mean_len", "512", "--decode_mean_len", "32",
        "--cluster", "data/clusters/8_h100/tp8_gddr7_32g.json",
        "--kv_transfer_config", "data/kv_transfer/mooncake_store_hbf.json",
        "--model", "data/psla/qwen3-32b.json", "--qps", "10",
    ],
    "hbf_traceA_qwen3_32b_h100_hbf1": COMMON + [
        "--request_count", "300", "--workload_type", "qwen_jsonl", "--dataset_path", str(TRACE_A),
        "--cluster", "data/clusters/8_h100/tp8_gddr7_32g.json",
        "--kv_transfer_config", "data/kv_transfer/mooncake_store_hbf.json",
        "--model", "data/psla/qwen3-32b.json", "--qps", "1",
    ],
    "hbf_traceA_qwen3_32b_h100_ssd_hbf1": COMMON + [
        "--request_count", "300", "--workload_type", "qwen_jsonl", "--dataset_path", str(TRACE_A),
        "--cluster", "data/clusters/8_h100/tp8_gddr7_32g.json",
        "--kv_transfer_config", "data/kv_transfer/mooncake_store_ssd_capacity_matched.json",
        "--model", "data/psla/qwen3-32b.json", "--qps", "1",
    ],
}
