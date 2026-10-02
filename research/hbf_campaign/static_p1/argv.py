"""Original case arguments without importing the old Parquet/Arrow logger."""
from pathlib import Path
from typing import Any

def case_argv(case: dict[str, Any], result_dir: Path) -> list[str]:
    runtime, serving, model, trace = (case[k] for k in ("runtime", "serving", "model", "trace"))
    argv = [
        "--qps", str(serving["target_qps_node"]),
        "--batching", "paged-attn", "--block_size", str(serving["block_tokens"]),
        "--model", runtime["model_psla_file"],
        "--cluster", runtime["cluster_file"],
        "--dataset_path", trace["plan_file"], "--workload_type", "qwen_jsonl",
        "--request_count", str(trace["request_count"]),
        "--max_parallem_sum", str(serving["max_active_per_replica"]),
        "--max_num_batched_tokens", str(serving["max_step_tokens"]),
        "--effective_max_context_tokens", str(serving["max_context_tokens"]),
        "--kv_allocation_mode", serving["kv_allocation_mode"],
        "--tensor_parallel_size", str(model["tp"]),
        "--pipeline_parallel_size", str(model["pp"]),
        "--data_parallel_size", str(model["dp"]),
        "--no-enable_expert_parallel",
        "--random_seed", str(serving["seed"]),
        "--prefix_cache", "on" if serving["prefix_cache"] else "off",
        "--dp_affinity_policy", "stable_hash",
        "--verbose", "none", "--data_root", runtime["data_root"],
        "--latency_backend", runtime["latency_backend"],
        "--latency_fallback", runtime["latency_fallback"],
        "--decode_attention_grouping", runtime["decode_attention_grouping"],
        "--results_path", str(result_dir),
    ]
    if runtime.get("operator_backend") is not None:
        argv += ["--operator_backend", runtime["operator_backend"]]
    if runtime.get("memory_system_profile_file") is not None:
        argv += ["--memory_system_profile", runtime["memory_system_profile_file"]]
    return argv

