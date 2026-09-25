"""Read-only H100 M7 A0 single-request capacity audit for complete trace plans."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "tokensim-hbf/data"
sys.path.insert(0, str(REPO / "tokensim-hbf"))

import simpy

from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.errors import ConfigurationError
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.hbm_resident import HBMResidentMemorySystem, HBMResidentProfile
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request


def audit(plans_dir: Path) -> dict:
    context = HardwareContext.load(DATA)
    model = context.model("kimi-k2.7-code-int4")
    parallel = ParallelConfig(tensor_parallel_size=8, data_parallel_size=1)
    device = context.device("h100_hbm_control_v1")
    cluster = ClusterConfig.from_file(
        DATA / "clusters/hbf_arch_v1/m7_a0_h100_tp8.json"
    )
    psla = PSLAConfig.from_file(
        DATA / "psla/hbf_arch_v1/kimi-k2.7-code-int4.json"
    )
    policies = {}
    for label, enabled, name in (
        ("off", False, "a0_h100_hbm_resident_v1.json"),
        ("on", True, "a0_h100_hbm_resident_prefix_on_v1.json"),
    ):
        path = DATA / "memory_systems/hbf_arch_v1" / name
        profile = HBMResidentProfile.from_file(path)
        cache = CacheConfig(
            16, device, model, parallel_config=parallel,
            prefix_cache_enabled=enabled,
            prefix_state_snapshots_enabled=enabled,
            prefix_snapshot_capacity_bytes=(
                profile.prefix_snapshot_capacity_bytes_per_rank if enabled else 0
            ),
        )
        system = HBMResidentMemorySystem(profile, model, device, cache)
        available_blocks = cache.num_gpu_blocks - 1  # vLLM permanent null block
        allocator_upper_tokens = available_blocks * cache.block_size
        resident_bytes_for_kv = (
            system.capacity_bytes - system.weight_bytes
            - system.fixed_workspace_bytes
            - system.activation_workspace_bytes_per_token
        )
        resident_upper_tokens = (
            math.floor(resident_bytes_for_kv /
                       (cache.block_size * cache.size_per_token))
            * cache.block_size
        )
        engine = LLMEngine(
            env=simpy.Environment(), block_size=16, batching="paged-attn",
            kv_transfer_config=cluster.effective_kv_transfer(),
            psla_config=psla, cluster_config=cluster, hardware=context,
            parallel_config=cluster.parallel_config,
            prefill_worker_pool_type="round_robin",
            decode_worker_pool_type="round_robin",
            max_parallem_sum=256, latency_backend_type="analytical",
            prefix_cache_enabled=enabled, kv_allocation_mode="scheduled",
            max_num_batched_tokens=8192,
            dp_affinity_policy="stable_hash",
            memory_system_profile_path=str(path),
        )
        one_over = Request(0, allocator_upper_tokens, 1, block_size=16)
        rejected_before_run = False
        try:
            engine.validate_request_capacity([one_over])
        except ConfigurationError:
            rejected_before_run = True
        if not rejected_before_run:
            raise AssertionError("oversized M7 H100 A0 request was not rejected before simulation")
        engine.validate_request_capacity([Request(1, 16, 1, block_size=16)])
        policies[label] = {
            "profile_file": str(path.relative_to(REPO)),
            "stored_weight_bytes_per_rank": system.weight_bytes,
            "runtime_reserved_bytes_per_rank": int(device.memory_reserved_bytes.value),
            "fixed_dequant_workspace_bytes_per_rank": system.dequant_workspace_bytes,
            "kv_bytes_per_token_per_rank": cache.size_per_token,
            "allocator_blocks_after_null": available_blocks,
            "allocator_request_total_token_upper_bound": allocator_upper_tokens,
            "one_token_workspace_resident_upper_bound_tokens": resident_upper_tokens,
            "oversized_request_rejected_before_env_run": True,
            "effective_non_kv_snapshot_quota_bytes": cache.prefix_snapshot_capacity_bytes,
        }
    if (policies["off"]["allocator_request_total_token_upper_bound"]
            != policies["on"]["allocator_request_total_token_upper_bound"]):
        raise AssertionError("full-KV-only M7 on/off capacity should match")
    threshold = min(
        policies["off"]["allocator_request_total_token_upper_bound"],
        policies["off"]["one_token_workspace_resident_upper_bound_tokens"],
    )
    traces = {}
    for trace in ("traceA", "traceB", "coder", "thinking"):
        plan = plans_dir / f"{trace}_q4_root_v1.jsonl"
        metadata = json.loads(plan.with_suffix(".jsonl.meta.json").read_text())
        count = allocator_oversized = resident_oversized = 0
        maximum = 0
        with plan.open("r", encoding="utf-8") as handle:
            for raw in handle:
                if not raw.strip():
                    continue
                row = json.loads(raw)
                total = int(row["input_length"]) + int(row["output_length"])
                count += 1
                maximum = max(maximum, total)
                allocator_oversized += total > policies["off"][
                    "allocator_request_total_token_upper_bound"]
                resident_oversized += total > threshold
        if count != metadata["request_count"]:
            raise ValueError("trace request count differs from audited sidecar")
        traces[trace] = {
            "reference_plan_sha256": metadata["plan_sha256"],
            "request_count": count,
            "max_requested_total_tokens": maximum,
            "request_count_above_allocator_upper_bound": allocator_oversized,
            "request_count_above_one_token_resident_upper_bound": resident_oversized,
        }
    return {
        "schema_version": "hbf-h100-m7-a0-capacity-audit-v1",
        "status": "read_only_capacity_outcome_not_simulator_failure",
        "model_id": "M7", "architecture_id": "A0", "platform": "H100",
        "node_qps": 4, "policies": policies, "traces": traces,
        "interpretation": (
            "Requests above the allocator bound cannot be admitted under the fixed "
            "model/TP/HBM profile; benchmark validates the full request list before "
            "env.run, so this is a declared capacity-infeasible workload outcome. "
            "No request is deleted, length shortened or QPS changed. Requests below "
            "the bound are not guaranteed feasible under concurrent workspace/state."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    value = audit(args.plans_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps({"out": str(args.out), "status": value["status"]}))


if __name__ == "__main__":
    main()
