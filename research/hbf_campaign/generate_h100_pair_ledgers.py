"""Generate H100 prefix-off full ledgers and prefix-on overlays for all 8x4 pairs.

This is a core/configuration preparation tool. It does not create trace cases,
change an approval, submit a queue entry or run a simulator trace.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "tokensim-hbf/data"
sys.path.insert(0, str(REPO / "tokensim-hbf"))

from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.parallel_config import ParallelConfig, ParallelRankInfo
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import HbfSramMemorySystem, MemorySystemProfile
from TokenSim.hardware.ced_engram_memory import CEDEngramMemorySystem
from TokenSim.hardware.dense_attention_memory import DenseAttentionMemorySystem
from TokenSim.hardware.hbm_resident import HBMResidentMemorySystem, HBMResidentProfile
from TokenSim.hardware.hybrid_moe_memory import HybridMoeMemorySystem
from TokenSim.hardware.mla_moe_memory import MLAMoeMemorySystem
from TokenSim.hardware.prefix_state import requires_prefix_snapshot, snapshot_layout, snapshot_pieces
from TokenSim.hardware.sparse_moe_memory import SparseMoeMemorySystem
from TokenSim.latency import build_latency_backend

from research.hbf_campaign.prefix_pair import SNAPSHOT_MINIMUM


MODELS = (
    ("M1", "qwen3.5-35b-a3b-fp8", 2, 4, HybridMoeMemorySystem),
    ("M2", "qwen3.5-397b-a17b-fp8", 8, 1, HybridMoeMemorySystem),
    ("M3", "kimi-linear-48b-a3b-bf16", 2, 4, HybridMoeMemorySystem),
    ("M4", "gdn2-1.3b-pure", 1, 8, HbfSramMemorySystem),
    ("M5", "deepseek-v4-flash-fp4", 4, 2, SparseMoeMemorySystem),
    ("M6", "deepseek-v4.1-flash-fp4", 8, 1, CEDEngramMemorySystem),
    ("M7", "kimi-k2.7-code-int4", 8, 1, MLAMoeMemorySystem),
    ("M8", "llama-3.1-405b-fp8", 8, 1, DenseAttentionMemorySystem),
)
OFF_PROFILE = {
    "A0": "a0_h100_hbm_resident_v1.json",
    "A1": "a1_h100_hbm_cm7v_ssd_v1.json",
    "A2": "a2_h100_hbf_sram_v1.json",
    "A3": "a3_h100_h3_hbm_hbf_v1.json",
}
ON_PROFILE = {key: value.replace("_v1.json", "_prefix_on_v1.json")
              for key, value in OFF_PROFILE.items()}
OFF_DIR = HERE / "profiles/h100_off_residency"
ON_DIR = HERE / "profiles/h100_prefix_on_residency"
COMPARISON = "whole_prefix_serving_strategy_on_vs_off_not_isolated_prefix_hit"
ARCH_CATALOG = HERE / "profiles/h100_architectures_v1.json"
BINDINGS = HERE / "profiles/h100_core_pair_bindings_v1.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path: Path) -> str:
    return str(path.relative_to(REPO))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def build_arch_catalog() -> None:
    source = HERE / "profiles/b200_architectures_v1_a1_cm7v.json"
    catalog = json.loads(source.read_text())
    catalog["schema_version"] = "hbf-memory-architecture-profile-h100-v1"
    catalog["source"] = (
        "accepted B200 A1/media controls plus PLAN H100 capacity and "
        "3.35e12 B/s grade-D shared entry/HBM research budget"
    )
    catalog["platform"] = "H100 compute research configuration"
    architectures = catalog["architectures"]
    for aid in ("A0", "A1"):
        architectures[aid]["hbm_capacity_bytes_per_gpu"] = 80 << 30
    architectures["A0"]["native_hbm_read_Bps_per_gpu"] = 3_350_000_000_000
    architectures["A0"]["native_hbm_write_Bps_per_gpu"] = 3_350_000_000_000
    architectures["A1"]["hbm_array_read_Bps_per_gpu"] = 3_350_000_000_000
    architectures["A1"]["hbm_array_write_Bps_per_gpu"] = 3_350_000_000_000
    architectures["A1"]["hbm_near_cache_extra_catalog_reserve_bytes"] = 0
    architectures["A1"]["ssd_small_io_status"] = (
        "derived_reference_grade_D_accepted_research_not_direct_measurement"
    )
    architectures["A2"]["shared_gpu_entry_Bps_per_direction"] = 3_350_000_000_000
    a3 = architectures["A3"]
    for field in ("hbm_array_read_Bps_per_gpu", "hbm_array_write_Bps_per_gpu",
                  "hbm_array_shared_read_write_Bps_per_gpu",
                  "shared_gpu_entry_Bps_per_direction",
                  "shared_gpu_entry_shared_read_write_Bps"):
        a3[field] = 3_350_000_000_000
    a3["shared_gpu_entry_bus_semantics"] = (
        "one_shared_read_write_cap_not_additive_with_HBM_array"
    )
    a3["hbm_array_bandwidth_status"] = "research_assumption_grade_D_not_measured_H100_H3"
    write_json(ARCH_CATALOG, catalog)


def cluster_file(mid: str, aid: str, tp: int, dp: int) -> Path:
    suffix = f"tp{tp}_dp{dp}" if dp > 1 and not (mid == "M4" and aid in {"A2", "A3"}) else (
        "dp8" if mid == "M4" and aid in {"A2", "A3"} else f"tp{tp}"
    )
    path = DATA / "clusters/hbf_arch_v1" / f"{mid.lower()}_{aid.lower()}_h100_{suffix}.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def finite_system(klass, profile, model, device, tp: int, tp_rank: int):
    if klass is HbfSramMemorySystem:
        return klass(profile, model, device,
                     tensor_parallel_size=1, pipeline_parallel_size=1)
    return klass(profile, model, device,
                 tensor_parallel_size=tp, tp_rank=tp_rank)


def a0_rank(cache: CacheConfig, memory: HBMResidentMemorySystem,
            profile: HBMResidentProfile, device) -> dict:
    return {
        "resident_weight_bytes": memory.weight_bytes,
        "full_kv_bytes_per_token": math.ceil(cache.size_per_token),
        "window_kv_bytes_per_token": math.ceil(cache.sliding_bytes_per_token),
        "sliding_window_tokens": cache.sliding_window,
        "fixed_linear_state_bytes_per_request": math.ceil(cache.linear_state_bytes),
        "fixed_sparse_compressor_state_bytes_per_request": math.ceil(
            cache.sparse_compressor_state_bytes
        ),
        "activation_workspace_bytes_per_step_token": memory.activation_workspace_bytes_per_token,
        "fixed_workspace_bytes": memory.fixed_workspace_bytes,
        "request_state_bytes_by_context_tokens": {
            str(count): memory._request_state_bytes(0, count)
            for count in (0, 1, 8192, 131072)
        },
        "hbm_capacity_bytes": profile.capacity_bytes,
        "hbm_device_reserved_bytes": math.ceil(device.memory_reserved_bytes.value),
        "hbm_usable_bytes": math.ceil(memory.capacity_bytes),
        "rank_weight_plus_zero_context_state_and_fixed_workspace_bytes": (
            memory.weight_bytes + memory._request_state_bytes(0, 0)
            + memory.fixed_workspace_bytes
        ),
    }


def snapshot_samples(model, cache: CacheConfig, aid: str) -> list[dict]:
    page = 0 if aid == "A0" else 4096
    samples = []
    for previous, tokens in ((0, 16), (16, 32)):
        layout = snapshot_layout(model, cache, tokens, previous)
        pieces = snapshot_pieces(model, cache, tokens, previous)
        payload = sum(piece.stored_bytes for piece in pieces)
        charged = (sum(math.ceil(piece.stored_bytes / page) * page
                       for piece in pieces) if page else layout.stored_bytes)
        if payload != layout.stored_bytes:
            raise ValueError("H100 snapshot pieces do not conserve payload")
        if requires_prefix_snapshot(model, cache) and charged > cache.prefix_snapshot_capacity_bytes:
            raise ValueError("one H100 snapshot exceeds the declared quota")
        samples.append({
            "previous_tokens": previous, "boundary_tokens": tokens,
            "layout": asdict(layout), "checkpoint_bytes": layout.checkpoint_bytes,
            "stored_bytes": layout.stored_bytes, "piece_count": len(pieces),
            "page_aligned_charge_bytes": charged,
            "page_padding_bytes": charged - layout.stored_bytes,
            "piece_kinds": sorted({piece.kind for piece in pieces}),
        })
    return samples


def build() -> dict:
    build_arch_catalog()
    context = HardwareContext.load(DATA)
    roster_path = HERE / "profiles/model_roster_v1_1.json"
    roster = json.loads(roster_path.read_text())["models"]
    audit_rows = []
    for mid, model_id, tp, dp, klass in MODELS:
        model_path = DATA / "models" / f"{model_id}.yaml"
        psla_path = DATA / "psla/hbf_arch_v1" / f"{model_id}.json"
        b200_a0 = HERE / "profiles/a0_residency" / f"{mid.lower()}_a0_tensor_residency.json"
        source_revision = json.loads(b200_a0.read_text())["source_revision"]
        model = context.model(model_id)
        parallel = ParallelConfig(tensor_parallel_size=tp, data_parallel_size=dp)
        for aid in OFF_PROFILE:
            off_profile_path = DATA / "memory_systems/hbf_arch_v1" / OFF_PROFILE[aid]
            on_profile_path = DATA / "memory_systems/hbf_arch_v1" / ON_PROFILE[aid]
            off_profile = (HBMResidentProfile.from_file(off_profile_path) if aid == "A0"
                           else MemorySystemProfile.from_file(off_profile_path))
            on_profile = (HBMResidentProfile.from_file(on_profile_path) if aid == "A0"
                          else MemorySystemProfile.from_file(on_profile_path))
            device = context.device(off_profile.device_id)
            device_path = DATA / "devices" / f"{device.device_id}.yaml"
            cluster = cluster_file(mid, aid, tp, dp)
            raw_cluster = json.loads(cluster.read_text())
            if (raw_cluster["num_workers"] != 8
                    or raw_cluster["parallel_config"]["tensor_parallel_size"] != tp
                    or raw_cluster["parallel_config"]["data_parallel_size"] != dp
                    or raw_cluster["topology"] != "common_fabric_v1"
                    or on_profile.device_id != off_profile.device_id):
                raise ValueError(f"{mid}:{aid} H100 off/on cluster/profile mismatch")
            quota = int(on_profile.prefix_snapshot_capacity_bytes_per_rank)
            rank_off = []
            rank_on = []
            for index in range(8):
                info = ParallelRankInfo.from_global_rank(index, parallel)
                kwargs = {"parallel_config": parallel, "rank_info": info}
                off_cache = CacheConfig(16, device, model,
                                        prefix_cache_enabled=False, **kwargs)
                on_cache = CacheConfig(
                    16, device, model, prefix_cache_enabled=True,
                    prefix_state_snapshots_enabled=quota > 0,
                    prefix_snapshot_capacity_bytes=quota, **kwargs,
                )
                if aid == "A0":
                    off_system = HBMResidentMemorySystem(off_profile, model, device, off_cache)
                    on_system = HBMResidentMemorySystem(on_profile, model, device, on_cache)
                    off_rank = a0_rank(off_cache, off_system, off_profile, device)
                    internal_tile = None
                    on_dequant = on_system.dequant_workspace_bytes
                    on_fixed_total = on_system.fixed_workspace_bytes
                else:
                    off_system = finite_system(klass, off_profile, model, device, tp, info.tp_rank)
                    on_system = finite_system(klass, on_profile, model, device, tp, info.tp_rank)
                    off_rank = off_system.residency_ledger(index)
                    internal_tile = on_system._max_token_tile()
                    on_dequant = on_system.dequant_workspace_bytes_per_stack
                    on_fixed_total = None
                    if internal_tile < 1:
                        raise ValueError(f"{mid}:{aid}:rank{index} has no one-token H100 tile")
                if aid == "A0" and (
                    off_rank["rank_weight_plus_zero_context_state_and_fixed_workspace_bytes"]
                    >= off_rank["hbm_usable_bytes"]
                    or on_system.weight_bytes + on_system._request_state_bytes(0, 0)
                    + on_system.fixed_workspace_bytes + on_cache.prefix_snapshot_capacity_bytes
                    >= on_system.capacity_bytes
                ):
                    raise ValueError(f"{mid}:{aid}:rank{index} H100 HBM capacity infeasible")
                off_rank["rank_id"] = index
                off_rank["tp_rank"] = info.tp_rank
                off_rank["dp_rank"] = info.dp_rank
                rank_off.append(off_rank)
                rank_on.append({
                    "rank_id": index, "tp_rank": info.tp_rank, "dp_rank": info.dp_rank,
                    "non_kv_snapshot_required": requires_prefix_snapshot(model, on_cache),
                    "effective_snapshot_quota_bytes": on_cache.prefix_snapshot_capacity_bytes,
                    "snapshot_backing_tier": ("hbm" if aid == "A0" else
                                              "ssd" if aid == "A1" else "hbf"),
                    "off_allocator_blocks": off_cache.num_gpu_blocks,
                    "on_allocator_blocks": on_cache.num_gpu_blocks,
                    "on_internal_token_tile_limit": internal_tile,
                    "on_dequant_workspace_bytes": on_dequant,
                    "on_total_fixed_workspace_bytes": on_fixed_total,
                })
            off_path = OFF_DIR / f"{mid.lower()}_{aid.lower()}_h100_tensor_residency.json"
            off_ledger = {
                "schema_version": "hbf-h100-off-residency-bundle-v1",
                "status": "config_candidate_pending_manager_review",
                "architecture_id": aid, "platform": "H100", "model_id": mid,
                "model_name": model_id, "group": roster[mid]["group"],
                "source_revision": source_revision,
                "source_model": relative(model_path), "source_model_sha256": digest(model_path),
                "source_psla": relative(psla_path), "source_psla_sha256": digest(psla_path),
                "source_device": relative(device_path), "source_device_sha256": digest(device_path),
                "source_cluster": relative(cluster), "source_cluster_sha256": digest(cluster),
                "source_memory_profile": relative(off_profile_path),
                "source_memory_profile_sha256": digest(off_profile_path),
                "source_b200_model_ledger": relative(b200_a0),
                "source_b200_model_ledger_sha256": digest(b200_a0),
                "source_architecture_catalog": relative(ARCH_CATALOG),
                "source_architecture_catalog_sha256": digest(ARCH_CATALOG),
                "derivation": "actual H100 CacheConfig/HBMResident or finite-memory residency_ledger for every rank",
                "tp": tp, "dp": dp, "pp": 1, "ep": 1,
                "ranks": rank_off,
                "evidence_grade": "D_analytical_platform_profiles_not_measured_H100_HBF",
            }
            write_json(off_path, off_ledger)
            sample_cache = CacheConfig(
                16, device, model, parallel_config=parallel,
                prefix_cache_enabled=True,
                prefix_state_snapshots_enabled=quota > 0,
                prefix_snapshot_capacity_bytes=quota,
            )
            on_path = ON_DIR / f"{mid.lower()}_{aid.lower()}_h100_prefix_on_residency.json"
            on_ledger = {
                "schema_version": "hbf-prefix-on-residency-overlay-v1",
                "status": "config_candidate_pending_H100_off_manifest_binding",
                "model_id": mid, "architecture_id": aid, "platform": "H100",
                "model_revision": source_revision,
                "model_profile_file": relative(model_path),
                "model_profile_sha256": digest(model_path),
                "device_profile_file": relative(device_path),
                "device_profile_sha256": digest(device_path),
                "cluster_profile_file": relative(cluster),
                "cluster_profile_sha256": digest(cluster),
                "prefix_memory_profile_file": relative(on_profile_path),
                "prefix_memory_profile_sha256": digest(on_profile_path),
                "base_off_ledger_file": relative(off_path),
                "base_off_ledger_sha256": digest(off_path),
                "base_off_manifest_file_sha256s": [],
                "source_architecture_catalog_file": relative(ARCH_CATALOG),
                "source_architecture_catalog_sha256": digest(ARCH_CATALOG),
                "comparison_interpretation":
                    "whole_prefix_serving_strategy_on_vs_off_not_isolated_prefix_hit",
                "prefix_policy_differences": [
                    "full_KV_block_and_snapshot_boundary_16_with_capacity_bounded_execution_tile",
                    "content_based_state_placement",
                    "finite_non_KV_snapshot_quota",
                    "active_ancestor_pin_retention_until_release_or_preemption",
                    "snapshot_read_write_and_page_padding_charge",
                ],
                "required_state_classes_provisional": [
                    "prefix_block_mapping", "reuse_token_boundary", *SNAPSHOT_MINIMUM[mid]
                ],
                "profile_snapshot_quota_bytes_per_rank": quota,
                "effective_snapshot_quota_bytes_per_rank": sample_cache.prefix_snapshot_capacity_bytes,
                "non_kv_snapshot_required": requires_prefix_snapshot(model, sample_cache),
                "snapshot_piece_page_bytes": 0 if aid == "A0" else 4096,
                "internal_token_tile_policy": (
                    "not_applicable_hbm_resident" if aid == "A0"
                    else "capacity_bounded_dynamic"
                ),
                "snapshot_layout_samples": snapshot_samples(model, sample_cache, aid),
                "tp": tp, "dp": dp, "pp": 1, "ep": 1,
                "ranks": rank_on,
                "evidence_grade": "D_analytical_state_geometry_and_quota_not_measured",
            }
            write_json(on_path, on_ledger)
            backend = build_latency_backend(
                "analytical", device=device, model=model,
                parallel_config=parallel,
            )
            expert_dtype = (backend._routed_expert_execution_dtype()
                            if model.is_moe else None)
            audit_rows.append({
                "model_id": mid, "model_name": model_id,
                "group": roster[mid]["group"], "architecture_id": aid,
                "device_id": device.device_id, "tp": tp, "dp": dp,
                "max_rank_stored_weight_bytes": max(
                    int(row.get("resident_weight_bytes", row.get("rank_stored_weight_bytes", 0)))
                    if aid == "A0" else int(sum(
                        item.get("rank_stored_bytes", 0) or 0
                        for item in row["rows"]
                        if item.get("global_stored_bytes") is not None
                    )) for row in rank_off
                ),
                "full_kv_bytes_per_token_per_rank": math.ceil(sample_cache.size_per_token),
                "window_kv_bytes_per_token_per_rank": math.ceil(
                    sample_cache.sliding_bytes_per_token
                ),
                "linear_state_bytes_per_request_rank": math.ceil(sample_cache.linear_state_bytes),
                "sparse_compressor_state_bytes_per_request_rank": math.ceil(
                    sample_cache.sparse_compressor_state_bytes
                ),
                "checkpoint_storage_dtype": model.dtype,
                "routed_expert_source_module_dtype": (
                    model.module_dtype("routed_expert") if model.is_moe else None
                ),
                "routed_expert_execution_dtype": expert_dtype,
                "routed_expert_scale_bytes_global": sum(
                    part.scale_bytes for part in model.weight_components
                    if part.access_pattern == "routed_expert"
                ),
                "native_fp4_pipe": "nvfp4" in device.peak_compute,
                "off_prefix_cache": False, "on_prefix_cache": True,
                "off_ledger_file": relative(off_path), "off_ledger_sha256": digest(off_path),
                "on_overlay_file": relative(on_path), "on_overlay_sha256": digest(on_path),
                "on_profile_snapshot_quota_bytes": quota,
                "on_effective_snapshot_quota_bytes": sample_cache.prefix_snapshot_capacity_bytes,
                "on_snapshot_16_payload_bytes": on_ledger["snapshot_layout_samples"][0]["stored_bytes"],
                "on_snapshot_16_charged_bytes": on_ledger["snapshot_layout_samples"][0][
                    "page_aligned_charge_bytes"
                ],
                "a0_scheduled_allocator_max_total_tokens_per_request": (
                    (off_cache.num_gpu_blocks - 1) * off_cache.block_size
                    if aid == "A0" and not off_cache.zero_token_kv
                    and model.sparse_attention is None else None
                ),
                "a0_one_token_workspace_resident_upper_bound_tokens": (
                    math.floor((off_system.capacity_bytes - off_system.weight_bytes
                                - off_system.fixed_workspace_bytes
                                - off_system.activation_workspace_bytes_per_token)
                               / (off_cache.block_size * off_cache.size_per_token))
                    * off_cache.block_size
                    if aid == "A0" and off_cache.size_per_token
                    and not off_cache.zero_token_kv
                    and model.sparse_attention is None else None
                ),
                "a0_scalar_capacity_bound_status": (
                    "token_KV_only_upper_bound_not_full_concurrency_bound"
                    if aid == "A0" and not off_cache.zero_token_kv
                    and model.sparse_attention is None else
                    "not_applicable_variable_or_zero_token_state_accounting"
                    if aid == "A0" else "not_applicable_nonresident_architecture"
                ),
                "capacity_status": "one_token_workspace_feasible_all_8_ranks",
            })
    audit = {
        "schema_version": "hbf-h100-model-hardware-pair-audit-v1",
        "status": "candidate_pending_manager_review_and_S2_formal_manifest_binding",
        "models": 8, "architectures": 4, "prefix_states": [False, True],
        "fixed_node_qps": 4,
        "source_architecture_catalog_file": relative(ARCH_CATALOG),
        "source_architecture_catalog_sha256": digest(ARCH_CATALOG),
        "comparison_policy": COMPARISON,
        "rows": audit_rows,
    }
    audit_path = HERE / "profiles/h100_model_hardware_pair_audit.json"
    write_json(audit_path, audit)
    bindings = {
        "schema_version": "hbf-h100-core-pair-bindings-v1",
        "status": "candidate_core_and_ledger_inputs_pending_S2_manifest_generation",
        "platform": "H100", "fixed_node_qps": 4,
        "model_roster_file": relative(roster_path),
        "model_roster_sha256": digest(roster_path),
        "architecture_catalog_file": relative(ARCH_CATALOG),
        "architecture_catalog_sha256": digest(ARCH_CATALOG),
        "fabric_profile_file": relative(HERE / "profiles/common_fabric_v1.json"),
        "fabric_profile_sha256": digest(HERE / "profiles/common_fabric_v1.json"),
        "audit_file": relative(audit_path), "audit_sha256": digest(audit_path),
        "models": {}, "architectures": {}, "pairs": {},
    }
    for mid, model_id, tp, dp, _ in MODELS:
        model_path = DATA / "models" / f"{model_id}.yaml"
        psla_path = DATA / "psla/hbf_arch_v1" / f"{model_id}.json"
        b200_a0 = HERE / "profiles/a0_residency" / f"{mid.lower()}_a0_tensor_residency.json"
        bindings["models"][mid] = {
            "model_id": model_id, "group": roster[mid]["group"],
            "tp": tp, "dp": dp, "pp": 1, "ep": 1,
            "revision": json.loads(b200_a0.read_text())["source_revision"],
            "model_profile_file": relative(model_path),
            "model_profile_sha256": digest(model_path),
            "psla_file": relative(psla_path),
            "psla_sha256": digest(psla_path),
        }
        for aid in OFF_PROFILE:
            off = OFF_DIR / f"{mid.lower()}_{aid.lower()}_h100_tensor_residency.json"
            on = ON_DIR / f"{mid.lower()}_{aid.lower()}_h100_prefix_on_residency.json"
            cluster = cluster_file(mid, aid, tp, dp)
            bindings["pairs"][f"{mid}:{aid}"] = {
                "cluster_file": relative(cluster), "cluster_sha256": digest(cluster),
                "prefix_off_ledger_file": relative(off),
                "prefix_off_ledger_sha256": digest(off),
                "prefix_on_overlay_file": relative(on),
                "prefix_on_overlay_sha256": digest(on),
            }
    for aid in OFF_PROFILE:
        off = DATA / "memory_systems/hbf_arch_v1" / OFF_PROFILE[aid]
        on = DATA / "memory_systems/hbf_arch_v1" / ON_PROFILE[aid]
        off_profile = (HBMResidentProfile.from_file(off) if aid == "A0"
                       else MemorySystemProfile.from_file(off))
        device = DATA / "devices" / f"{off_profile.device_id}.yaml"
        bindings["architectures"][aid] = {
            "device_file": relative(device), "device_sha256": digest(device),
            "prefix_off_memory_profile_file": relative(off),
            "prefix_off_memory_profile_sha256": digest(off),
            "prefix_on_memory_profile_file": relative(on),
            "prefix_on_memory_profile_sha256": digest(on),
        }
    write_json(BINDINGS, bindings)
    return {"off_ledgers": len(list(OFF_DIR.glob("*.json"))),
            "on_overlays": len(list(ON_DIR.glob("*.json"))),
            "audit_rows": len(audit_rows), "audit_path": relative(audit_path),
            "architecture_catalog": relative(ARCH_CATALOG),
            "bindings": relative(BINDINGS)}


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
