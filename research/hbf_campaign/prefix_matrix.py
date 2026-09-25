"""Bind one prefix-on case to the selected off identity and on release assets."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from .contracts.schema import digest
from .prefix_actual import (ACTUAL_TEMPLATE_VERSION, POLICY_COMPARISON_SCOPE)
from .prefix_formal import (PREFIX_ON_PHASE, PREFIX_ON_SCHEMA_VERSION,
                            validate_prefix_on_case, validate_prefix_on_manifest)
from .prefix_pair import SNAPSHOT_SUPPORTED
from .capacity_outcome import build_declaration

PROFILE_BY_ARCH = {
    "A0": "a0_b200_hbm_resident_prefix_on_v1.json",
    "A1": "a1_b200_hbm_cm7v_ssd_prefix_on_v1.json",
    "A2": "a2_b200_hbf_sram_prefix_on_v1.json",
    "A3": "a3_b200_h3_hbm_hbf_prefix_on_v1.json",
}
RETENTION = "active_ancestor_pinned_until_release_or_preemption"
EVICTION = "finite_quota_lru_with_pinned_references"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_prefix_on_manifest(
    *, pending_template_file: Path, code_root: Path,
    off_inventory_file: Path, off_selection_review_file: Path,
    runtime_review_file: Path, ready: bool = False,
    profile_delta_review_file: Path | None = None,
    code_bridge_review_file: Path | None = None,
    h100_index_sha256: str | None = None,
) -> dict[str, Any]:
    code_root = code_root.resolve(strict=True)
    data = code_root / "tokensim-hbf/data"
    template = _read(Path(pending_template_file))
    if template.get("schema_version") != ACTUAL_TEMPLATE_VERSION or len(template.get("cases") or ()) != 128:
        raise ValueError("expected the manager-selected actual-off 128 pending template")
    platforms = {case.get("architecture", {}).get("platform") for case in template["cases"]}
    if len(platforms) != 1 or next(iter(platforms)) not in {"B200", "H100"}:
        raise ValueError("prefix-on template mixes or omits GPU platform")
    platform = next(iter(platforms))
    if template.get("phase") != f"{platform.lower()}_prefix_on_pending_actual_off_v1":
        raise ValueError("prefix-on template phase differs from selected platform")
    h100_index = None
    if platform == "H100":
        index_file = code_root / "research/hbf_campaign/profiles/h100_core_pair_bindings_v1.json"
        if not h100_index_sha256 or _sha(index_file) != h100_index_sha256:
            raise ValueError("H100 on needs exact manager-accepted core pair binding index")
        h100_index = _read(index_file)
    if (template.get("source_off_inventory_file_sha256") != _sha(Path(off_inventory_file))
            or template.get("off_selection_review_file_sha256")
            != _sha(Path(off_selection_review_file))):
        raise ValueError("selected off inventory/review identity changed")
    runtime_review = _read(Path(runtime_review_file))
    if (runtime_review.get("status") != "accepted_prefix_runtime_for_pilot_and_final_pair_binding"
            or runtime_review.get("integrated_commit")
            != "21791a843d3f3a6118865841e3cbf8a98b25463c"):
        raise ValueError("prefix runtime review differs from accepted core")
    commit = subprocess.check_output(
        ["git", "-C", str(code_root), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = bool(subprocess.check_output(
        ["git", "-C", str(code_root), "status", "--porcelain"], text=True
    ).strip())
    roster = code_root / "research/hbf_campaign/profiles/model_roster_v1_1.json"
    arch_default = code_root / "research/hbf_campaign/profiles/b200_architectures_v1.json"
    arch_a1 = code_root / "research/hbf_campaign/profiles/b200_architectures_v1_a1_cm7v.json"
    if h100_index is not None:
        arch_default = code_root / h100_index["architecture_catalog_file"]
        arch_a1 = arch_default
        if _sha(arch_default) != h100_index["architecture_catalog_sha256"]:
            raise ValueError("H100 architecture catalog differs from accepted index")
    fabric_spec = code_root / "research/hbf_campaign/profiles/common_fabric_v1.json"
    fabric_profile = data / "topologies/common_fabric_v1.yaml"
    roster_data = _read(roster)
    arch_data = {"default": _read(arch_default), "A1": _read(arch_a1)}
    fabric_data = _read(fabric_spec)
    delta_review = _read(profile_delta_review_file) if profile_delta_review_file else None
    bridge_review = _read(code_bridge_review_file) if code_bridge_review_file else None
    if ready and (delta_review is None or bridge_review is None):
        raise ValueError("formal-ready prefix-on needs profile-delta and off-to-on code bridge reviews")
    if delta_review is not None and (
            delta_review.get("status") != "approved"
            or delta_review.get("reviewer") != "manager"
            or delta_review.get("code_commit") != commit
            or delta_review.get("source_off_inventory_file_sha256")
               != template["source_off_inventory_file_sha256"]
            or len(delta_review.get("approved_on_case_ids") or ()) != 128):
        raise ValueError("prefix profile-delta review identity differs")
    if bridge_review is not None and (
            bridge_review.get("status") != "approved"
            or bridge_review.get("reviewer") != "manager"
            or bridge_review.get("on_code_commit") != commit
            or bridge_review.get("source_off_inventory_file_sha256")
               != template["source_off_inventory_file_sha256"]
            or len(bridge_review.get("approved_on_case_ids") or ()) != 128):
        raise ValueError("prefix off-to-on code bridge review identity differs")
    cases = []
    proposed_differences: dict[str, dict[str, Any]] = {}
    proposed_code_bridges: dict[str, dict[str, Any]] = {}
    for source in template["cases"]:
        case = copy.deepcopy(source)
        mid = case["model"]["id"]
        aid = case["architecture"]["id"]
        model_file = data / "models" / Path(case["model"]["profile_file"]).name
        device_file = data / "devices" / Path(case["architecture"]["profile_file"]).name
        psla_file = data / "psla/hbf_arch_v1" / Path(case["runtime"]["model_psla_file"]).name
        cluster_file = data / "clusters/hbf_arch_v1" / Path(case["runtime"]["cluster_file"]).name
        if h100_index is None:
            memory_file = data / "memory_systems/hbf_arch_v1" / PROFILE_BY_ARCH[aid]
            ledger_file = (code_root / "research/hbf_campaign/profiles/prefix_on_residency"
                           / f"{mid.lower()}_{aid.lower()}_prefix_on_residency.json")
        else:
            pair = h100_index["pairs"][f"{mid}:{aid}"]
            arch_entry = h100_index["architectures"][aid]
            memory_file = code_root / arch_entry["prefix_on_memory_profile_file"]
            ledger_file = code_root / pair["prefix_on_overlay_file"]
            for path, expected in (
                (model_file, h100_index["models"][mid]["model_profile_sha256"]),
                (device_file, arch_entry["device_sha256"]),
                (psla_file, h100_index["models"][mid]["psla_sha256"]),
                (cluster_file, pair["cluster_sha256"]),
                (memory_file, arch_entry["prefix_on_memory_profile_sha256"]),
                (ledger_file, pair["prefix_on_overlay_sha256"]),
            ):
                if _sha(path) != expected:
                    raise ValueError(f"{mid}:{aid} H100 accepted on asset SHA differs: {path}")
            if (source["runtime"]["memory_system_profile_sha256"]
                    != arch_entry["prefix_off_memory_profile_sha256"]
                    or source["tensor_residency_ledger"]["sha256"]
                    != pair["prefix_off_ledger_sha256"]):
                raise ValueError(f"{mid}:{aid} H100 selected off asset differs from accepted index")
        ledger = _read(ledger_file)
        tile_limits = {rank.get("on_internal_token_tile_limit")
                       for rank in ledger["ranks"]} if h100_index is not None else set()
        if h100_index is not None and len(tile_limits) != 1:
            raise ValueError(f"{mid}:{aid} H100 per-rank on tile limits differ")
        off_catalog_sha = source["architecture"]["approved_spec_sha256"]
        if off_catalog_sha == _sha(arch_a1):
            catalog, approved_arch = arch_a1, arch_data["A1"]
        elif off_catalog_sha == _sha(arch_default):
            catalog, approved_arch = arch_default, arch_data["default"]
        else:
            raise ValueError(f"{mid}:{aid} selected off architecture catalog unknown")
        if (case["model"]["approved_spec"] != roster_data["models"][mid]
                or case["architecture"]["spec"] != approved_arch["architectures"][aid]
                or case["fabric"]["spec"] != fabric_data
                or ledger["model_id"] != mid or ledger["architecture_id"] != aid
                or ledger["base_off_ledger_sha256"]
                   != case["paired_off"]["base_off_ledger_sha256"]):
            raise ValueError(f"{mid}:{aid} approved structure or overlay differs")
        # The full old ledger is identified by the selected source below;
        # the overlay stores its SHA and only the prefix-specific delta.
        case["model"].update({
            "approved_spec_file": str(roster),
            "approved_spec_sha256": _sha(roster),
            "profile_file": str(model_file),
            "profile_sha256": _sha(model_file),
        })
        case["architecture"].update({
            "approved_spec_file": str(catalog),
            "approved_spec_sha256": _sha(catalog),
            "profile_file": str(device_file),
            "profile_sha256": _sha(device_file),
        })
        case["fabric"].update({
            "approved_spec_file": str(fabric_spec),
            "approved_spec_sha256": _sha(fabric_spec),
            "profile_file": str(fabric_profile),
            "profile_sha256": _sha(fabric_profile),
        })
        case["runtime"].update({
            "model_psla_file": str(psla_file),
            "model_psla_sha256": _sha(psla_file),
            "cluster_file": str(cluster_file),
            "cluster_sha256": _sha(cluster_file),
            "memory_system_profile_file": str(memory_file),
            "memory_system_profile_sha256": _sha(memory_file),
            "data_root": str(data),
            "latency_backend": "analytical",
            "latency_fallback": "analytical_only",
            "operator_backend": None,
            "decode_attention_grouping": "ragged",
            "binding_state": "candidate_pending_manager_prefix_profile_diff_review",
        })
        case["tensor_residency_ledger"] = {
            "file": str(ledger_file), "sha256": _sha(ledger_file)
        }
        case["code"] = {"commit": commit, "dirty": dirty, "root": str(code_root)}
        if source.get("expected_capacity_preflight"):
            review_file = code_root / (
                "research/campaigns/hbf_arch_v1/reviews/"
                "H100_M7_A0_CAPACITY_INDEPENDENT_REVIEW.json"
            )
            case["expected_capacity_preflight"] = build_declaration(
                case, review_content_file=review_file,
            )
        if (case["model"]["profile_sha256"] != source["model"]["profile_sha256"]
                or case["model"]["approved_spec"] != source["model"]["approved_spec"]
                or case["architecture"]["spec"] != source["architecture"]["spec"]
                or case["architecture"]["profile_sha256"]
                   != source["architecture"]["profile_sha256"]
                or case["fabric"]["spec"] != source["fabric"]["spec"]
                or case["fabric"]["profile_sha256"] != source["fabric"]["profile_sha256"]
                or case["trace"] != source["trace"]
                or case["runtime"]["model_psla_sha256"]
                   != source["runtime"]["model_psla_sha256"]):
            raise ValueError(f"{case['case_id']}: non-prefix model/physical/trace/fabric input changed")
        reviewable = {
            "architecture.profile_sha256": (
                source["architecture"]["profile_sha256"],
                case["architecture"]["profile_sha256"]),
            "runtime.cluster_sha256": (
                source["runtime"]["cluster_sha256"],
                case["runtime"]["cluster_sha256"]),
            "runtime.memory_system_profile_sha256": (
                source["runtime"]["memory_system_profile_sha256"],
                case["runtime"]["memory_system_profile_sha256"]),
            "tensor_residency_ledger.sha256": (
                source["tensor_residency_ledger"]["sha256"],
                case["tensor_residency_ledger"]["sha256"]),
        }
        proposed_differences[case["case_id"]] = {
            "off_manifest_file_sha256": source["paired_off"]["manifest_file_sha256"],
            "off_configuration_sha256": source["paired_off"]["configuration_sha256"],
            "off_code_commit": source["paired_off"]["code_commit"],
            "off_run_key": source["paired_off"]["run_key_if_formal"],
            "on_code_commit": commit,
            "unchanged_architecture_spec_sha256": digest(source["architecture"]["spec"]),
            "unchanged_model_profile_sha256": case["model"]["profile_sha256"],
            "unchanged_fabric_profile_sha256": case["fabric"]["profile_sha256"],
            "trace_plan_sha256": case["trace"]["plan_sha256"],
            "approved_differences": {
                field: {"off": old, "on": new}
                for field, (old, new) in reviewable.items() if old != new
            },
        }
        proposed_code_bridges[case["case_id"]] = {
            "off_manifest_file_sha256": source["paired_off"]["manifest_file_sha256"],
            "off_configuration_sha256": source["paired_off"]["configuration_sha256"],
            "off_code_commit": source["paired_off"]["code_commit"],
            "off_run_key": source["paired_off"]["run_key_if_formal"],
            "on_code_commit": commit,
            "model_profile_sha256": case["model"]["profile_sha256"],
            "architecture_profile_sha256": case["architecture"]["profile_sha256"],
            "fabric_profile_sha256": case["fabric"]["profile_sha256"],
            "trace_plan_sha256": case["trace"]["plan_sha256"],
            "non_prefix_numeric_equivalence_status":
                "pending_manager_cold_warm_and_model_operator_review",
        }
        case["capability"] = {
            "state": "supported",
            "reason": "accepted core prefix mechanisms; per-case policy/config review pending",
        }
        obs = case["required_observability"]
        obs["status"] = "frozen"
        required_counters = [
            "prefix_snapshot_write_bytes", "prefix_snapshot_padding_write_bytes",
            "prefix_snapshot_restores", "prefix_snapshot_used_bytes",
            "prefix_snapshot_capacity_bytes", "prefix_snapshot_evictions",
        ]
        if aid != "A0":
            required_counters.append("prefix_snapshot_read_bytes")
        for name in required_counters:
            if name not in obs["counter_names"]:
                obs["counter_names"].append(name)
        if "prefix_state_snapshot" not in obs["required_capabilities"]:
            obs["required_capabilities"].append("prefix_state_snapshot")
        case["prefix_policy"] = {
            "comparison_interpretation": POLICY_COMPARISON_SCOPE,
            "prefix_kv_block_tokens": 16,
            "snapshot_boundary_tokens": 16,
            "internal_token_tile_policy": ledger["internal_token_tile_policy"],
            "internal_token_tile_limit_tokens": (
                ledger["internal_token_tile_limit_tokens"] if h100_index is None else
                next(iter(tile_limits))
            ),
            "content_based_state_placement": True,
            "snapshot_write_read_cost_status": "analytical_modeled",
            "snapshot_quota_bytes_per_rank": ledger["effective_snapshot_quota_bytes_per_rank"],
            "snapshot_piece_page_alignment_bytes": ledger["snapshot_piece_page_bytes"],
            "retention_policy": RETENTION,
            "eviction_policy": EVICTION,
            "policy_differences": ledger["prefix_policy_differences"],
            "profile_delta_review_state": (
                "manager_approved" if delta_review else "pending_manager_exact_case_review"
            ),
            "profile_delta_review_id": delta_review.get("review_id") if delta_review else None,
            "profile_delta_review_file_sha256": (
                _sha(Path(profile_delta_review_file)) if delta_review else None
            ),
            "non_prefix_numeric_bridge_review_state": (
                "manager_approved" if bridge_review else "pending_manager_exact_off_to_on_code_review"
            ),
            "non_prefix_numeric_bridge_review_id": (
                bridge_review.get("review_id") if bridge_review else None
            ),
            "non_prefix_numeric_bridge_review_file_sha256": (
                _sha(Path(code_bridge_review_file)) if bridge_review else None
            ),
        }
        restore = case["prefix_restore"]
        restore.update({
            "state": SNAPSHOT_SUPPORTED,
            "model_contract_status": "manager_approved",
            "manager_review_id": "PREFIX_RUNTIME_INTEGRATED_REVIEW:21791a8",
            "snapshot_capacity_bytes": ledger["effective_snapshot_quota_bytes_per_rank"],
            "snapshot_write_read_cost": "analytical_piece_read_write_and_padding",
            "snapshot_cost_evidence_sha256": _sha(ledger_file),
            "restore_boundary_evidence_sha256": _sha(Path(runtime_review_file)),
        })
        case["configuration_sha256"] = digest({
            key: value for key, value in case.items()
            if key != "configuration_sha256"
        })
        cases.append(case)
    if delta_review is not None:
        if (set(delta_review.get("approved_on_case_ids") or ())
                != set(proposed_differences)
                or delta_review.get("case_differences") != proposed_differences):
            raise ValueError("manager prefix profile-delta review differs per case")
    if bridge_review is not None:
        if (set(bridge_review.get("approved_on_case_ids") or ())
                != set(proposed_code_bridges)
                or bridge_review.get("case_code_pairs") != proposed_code_bridges):
            raise ValueError("manager prefix off-to-on numeric bridge differs per case")
    result = {
        "schema_version": PREFIX_ON_SCHEMA_VERSION,
        "campaign_id": "hbf_arch_v1",
        "phase": (PREFIX_ON_PHASE if platform == "B200" else "h100_prefix_on_v1"),
        "comparison_interpretation": POLICY_COMPARISON_SCOPE,
        "source_off_inventory_file": str(off_inventory_file),
        "source_off_inventory_file_sha256": _sha(Path(off_inventory_file)),
        "off_selection_review_file": str(off_selection_review_file),
        "off_selection_review_file_sha256": _sha(Path(off_selection_review_file)),
        "off_selection_review_id": template["off_selection_review_id"],
        "runtime_review_file_sha256": _sha(Path(runtime_review_file)),
        "profile_delta_review_file": (
            str(profile_delta_review_file) if profile_delta_review_file else None
        ),
        "profile_delta_review_file_sha256": (
            _sha(Path(profile_delta_review_file)) if profile_delta_review_file else None
        ),
        "code_bridge_review_file": (
            str(code_bridge_review_file) if code_bridge_review_file else None
        ),
        "code_bridge_review_file_sha256": (
            _sha(Path(code_bridge_review_file)) if code_bridge_review_file else None
        ),
        "prefix_followup": {"state": "current_on_phase", "paired_case_count": 128},
        "generation": {
            "method": "actual_approved_off_128_plus_exact_prefix_policy_overlays",
            "selected_off_manifest_count": template["generation"]["selected_off_manifest_count"],
            "model_roster_sha256": _sha(roster),
            "profile_delta_proposal_digest": digest(proposed_differences),
            "code_bridge_proposal_digest": digest(proposed_code_bridges),
        },
        "profile_delta_proposal": {
            "schema_version": "hbf-prefix-profile-deltas-v1",
            "status": "proposed_pending_manager_review",
            "code_commit": commit,
            "source_off_inventory_file_sha256": template["source_off_inventory_file_sha256"],
            "comparison_interpretation": POLICY_COMPARISON_SCOPE,
            "case_differences": proposed_differences,
        },
        "code_bridge_proposal": {
            "schema_version": "hbf-prefix-off-on-code-bridge-v1",
            "status": "proposed_pending_manager_review",
            "on_code_commit": commit,
            "source_off_inventory_file_sha256": template["source_off_inventory_file_sha256"],
            "comparison_interpretation": POLICY_COMPARISON_SCOPE,
            "case_code_pairs": proposed_code_bridges,
        },
        "formal_ready_case_ids": [case["case_id"] for case in cases] if ready else [],
        "cases": cases,
    }
    errors = validate_prefix_on_manifest(result)
    if errors:
        raise ValueError("prefix-on candidate invalid: " + "; ".join(errors[:8]))
    if ready:
        for case in cases:
            problems = validate_prefix_on_case(case, formal=True)
            if problems:
                raise ValueError(f"{case['case_id']}: " + "; ".join(problems[:8]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--off-inventory", type=Path, required=True)
    parser.add_argument("--off-selection-review", type=Path, required=True)
    parser.add_argument("--runtime-review", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ready", action="store_true")
    parser.add_argument("--profile-delta-review", type=Path)
    parser.add_argument("--code-bridge-review", type=Path)
    parser.add_argument("--h100-index-sha256")
    args = parser.parse_args()
    manifest = build_prefix_on_manifest(
        pending_template_file=args.template, code_root=args.code_root,
        off_inventory_file=args.off_inventory,
        off_selection_review_file=args.off_selection_review,
        runtime_review_file=args.runtime_review,
        ready=args.ready, profile_delta_review_file=args.profile_delta_review,
        code_bridge_review_file=args.code_bridge_review,
        h100_index_sha256=args.h100_index_sha256,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({
        "manifest_file": str(args.out), "manifest_sha256": _sha(args.out),
        "cases": len(manifest["cases"]),
        "formal_ready": len(manifest["formal_ready_case_ids"]),
        "code_commit": manifest["cases"][0]["code"]["commit"],
        "dirty": manifest["cases"][0]["code"]["dirty"],
    }))


if __name__ == "__main__":
    main()
