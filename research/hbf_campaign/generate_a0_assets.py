"""Regenerate eight reviewed A0 experiment ledgers and seven TP/DP clusters.

The ledgers mirror the accepted HBMResidentMemorySystem + CacheConfig equations.
They are experiment bindings, not source weight-header audits or GPU measurements.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "tokensim-hbf" / "data"
sys.path.insert(0, str(REPO / "tokensim-hbf"))

from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.hbm_resident import HBMResidentMemorySystem, HBMResidentProfile

CORE_COMMIT = "0923eedb7f9753b64f73c38fbc89aab7a7b45eab"
SELECTED = (
    ("M1", "qwen3.5-35b-a3b-fp8", 2),
    ("M2", "qwen3.5-397b-a17b-fp8", 8),
    ("M3", "kimi-linear-48b-a3b-bf16", 2),
    ("M4", "gdn2-1.3b-pure", 1),
    ("M5", "deepseek-v4-flash-fp4", 4),
    ("M6", "deepseek-v4.1-flash-fp4", 8),
    ("M7", "kimi-k2.7-code-int4", 8),
    ("M8", "llama-3.1-405b-fp8", 8),
)


def rel(path: Path) -> str:
    return str(path.relative_to(REPO))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    ctx = HardwareContext.load(DATA)
    profile_file = DATA / "memory_systems/hbf_arch_v1/a0_b200_hbm_resident_v1.json"
    device_file = DATA / "devices/b200_hbm_control_v1.yaml"
    cluster_dir = DATA / "clusters/hbf_arch_v1"
    template_file = cluster_dir / "m8_a0_b200_tp8.json"
    profile = HBMResidentProfile.from_file(profile_file)
    device = ctx.device(profile.device_id)
    template = json.loads(template_file.read_text())
    ledger_dir = HERE / "profiles" / "a0_residency"
    for mid, model_id, tp in SELECTED:
        dp = 8 // tp
        cluster_name = (f"{mid.lower()}_a0_b200_tp{tp}_dp{dp}.json"
                        if dp > 1 else f"{mid.lower()}_a0_b200_tp{tp}.json")
        cluster_file = cluster_dir / cluster_name
        cluster = json.loads(json.dumps(template))
        cluster["parallel_config"]["tensor_parallel_size"] = tp
        cluster["parallel_config"]["data_parallel_size"] = dp
        assert cluster["num_workers"] == 8 and cluster["worker_groups"][0]["num_workers"] == 8
        if mid == "M8":
            assert cluster == template
        else:
            write_json(cluster_file, cluster)
        source_ledger = DATA / "memory_systems/hbf_arch_v1" / f"{mid.lower()}_a2_tensor_residency.json"
        source = json.loads(source_ledger.read_text())
        model_file = REPO / source["source_model"]
        psla_file = DATA / "psla/hbf_arch_v1" / f"{model_id}.json"
        model = ctx.model(model_id)
        parallel = ParallelConfig(tensor_parallel_size=tp, data_parallel_size=dp)
        cache = CacheConfig(16, device, model, parallel_config=parallel,
                            prefix_cache_enabled=False)
        system = HBMResidentMemorySystem(profile, model, device, cache)
        rank = {
            "resident_weight_bytes": system.weight_bytes,
            "full_kv_bytes_per_token": math.ceil(cache.size_per_token),
            "window_kv_bytes_per_token": math.ceil(cache.sliding_bytes_per_token),
            "sliding_window_tokens": cache.sliding_window,
            "fixed_linear_state_bytes_per_request": math.ceil(cache.linear_state_bytes),
            "fixed_sparse_compressor_state_bytes_per_request": math.ceil(cache.sparse_compressor_state_bytes),
            "activation_workspace_bytes_per_step_token": system.activation_workspace_bytes_per_token,
            "fixed_workspace_bytes": system.fixed_workspace_bytes,
            "request_state_bytes_by_context_tokens": {
                str(n): system._request_state_bytes(0, n)
                for n in (0, 1, 8192, 131072)
            },
            "hbm_capacity_bytes": profile.capacity_bytes,
            "hbm_device_reserved_bytes": math.ceil(device.memory_reserved_bytes.value),
            "hbm_usable_bytes": math.ceil(system.capacity_bytes),
            "rank_weight_plus_zero_context_state_and_fixed_workspace_bytes": (
                system.weight_bytes + system._request_state_bytes(0, 0)
                + system.fixed_workspace_bytes
            ),
        }
        assert rank["rank_weight_plus_zero_context_state_and_fixed_workspace_bytes"] < rank["hbm_usable_bytes"]
        ranks = [
            {"rank_id": i, "tp_rank": i % tp, "dp_rank": i // tp, **rank}
            for i in range(8)
        ]
        ledger = {
            "schema_version": "hbf-a0-residency-v1",
            "status": "config_candidate_pending_manager_review",
            "architecture_id": "A0",
            "model_id": mid,
            "source_revision": source["source_revision"],
            "source_model": rel(model_file),
            "source_model_sha256": digest(model_file),
            "source_psla": rel(psla_file),
            "source_psla_sha256": digest(psla_file),
            "source_a2_model_ledger": rel(source_ledger),
            "source_a2_model_ledger_sha256": digest(source_ledger),
            "source_device": rel(device_file),
            "source_device_sha256": digest(device_file),
            "source_memory_profile": rel(profile_file),
            "source_memory_profile_sha256": digest(profile_file),
            "source_cluster": rel(cluster_file),
            "source_cluster_sha256": digest(cluster_file),
            "derivation_core_commit": CORE_COMMIT,
            "derivation": "CacheConfig plus HBMResidentMemorySystem; replicated across DP, TP rank local",
            "modeling_boundary": {
                "hbm_capacity_and_8TBps_shared_array": "research_assumption_grade_D",
                "weight_and_state_sources": "existing model profiles and reviewed source ledgers",
                "directional_traffic": "known structural KV writes; sparse/state/activation directions total-only",
                "component_energy": "not_modeled",
                "real_B200_validation": "not_measured",
            },
            "tp": tp, "dp": dp, "pp": 1, "ep": 1,
            "ranks": ranks,
        }
        target = ledger_dir / f"{mid.lower()}_a0_tensor_residency.json"
        write_json(target, ledger)
        print(mid, cluster_name, rel(target), rank["resident_weight_bytes"],
              rank["activation_workspace_bytes_per_step_token"])


if __name__ == "__main__":
    main()
