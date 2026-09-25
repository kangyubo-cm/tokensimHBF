"""Build the exact 128-case B200 prefix-off matrix and audit its inputs."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from .contracts.schema import (ARCHITECTURES, MODEL_TP_DP, SCHEMA_VERSION,
                               TRACE_EXPECTED, TRACES, digest, validate_case,
                               validate_manifest)
from .trace_plan import audit_plan, sha256_file
from .capacity_outcome import build_declaration

HERE = Path(__file__).resolve().parent
PROFILES = HERE / "profiles"
TRACE_ORDER = ("traceA", "thinking", "coder", "traceB")
PRIORITY_MODELS = {1: ("M1", "M2", "M3", "M4", "M5", "M6"),
                   2: ("M1", "M2", "M3", "M4", "M5", "M6"),
                   3: ("M7", "M8")}
PRIORITY_ARCHS = {1: ("A2", "A3"), 2: ("A0", "A1"),
                  3: ("A0", "A1", "A2", "A3")}


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _git_commit(root: Path) -> str:
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def _git_dirty(root: Path) -> bool:
    return bool(subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True).strip())


def _bound_file(bindings: dict[str, Any], category: str, key: str) -> tuple[str | None, str | None]:
    value = (bindings.get(category) or {}).get(key)
    if value is None:
        return None, None
    path = Path(value).resolve(strict=True)
    return str(path), sha256_file(path)


def build_manifest(*, plans_dir: Path, code_root: Path, source_dir: Path | None = None,
                   bindings: dict[str, Any] | None = None,
                   code_commit: str | None = None, platform: str = "B200") -> dict[str, Any]:
    bindings = bindings or {}
    if platform not in {"B200", "H100"}:
        raise ValueError("platform must be B200 or H100")
    if platform == "H100" and not bindings.get("architecture_catalog_file"):
        raise ValueError("H100 requires a reviewed architecture catalog binding")
    model_roster_path = PROFILES / "model_roster_v1_1.json"
    arch_catalog_path = Path(bindings.get("architecture_catalog_file")
                             or PROFILES / "b200_architectures_v1.json").resolve(strict=True)
    fabric_path = PROFILES / "common_fabric_v1.json"
    roster, arch_catalog, fabric = _read(model_roster_path), _read(arch_catalog_path), _read(fabric_path)
    roster_sha, arch_sha, fabric_sha = (sha256_file(p) for p in
                                         (model_roster_path, arch_catalog_path, fabric_path))
    if set(roster["models"]) != set(MODEL_TP_DP) or set(arch_catalog["architectures"]) != ARCHITECTURES:
        raise ValueError("profile roster differs from approved 8x4 matrix")
    trace_meta: dict[str, dict[str, Any]] = {}
    for tid in TRACES:
        meta_path = plans_dir / f"{tid}_q4_root_v1.jsonl.meta.json"
        meta = _read(meta_path)
        if (meta["request_count"], meta["input_tokens"], meta["output_tokens"]) != TRACE_EXPECTED[tid]:
            raise ValueError(f"{tid}: trace plan differs from audited full source")
        if meta["trace_id"] != tid or not meta.get("open_loop") or not meta.get("no_second_scaling"):
            raise ValueError(f"{tid}: invalid plan identity")
        meta["plan_path"] = str((plans_dir / f"{tid}_q4_root_v1.jsonl").resolve(strict=True))
        if source_dir is not None:
            meta["source_path"] = str((source_dir / f"qwen_{tid}_blksz_16.jsonl").resolve(strict=True))
        trace_meta[tid] = meta
    commit = code_commit or _git_commit(code_root)
    dirty = _git_dirty(code_root) if code_commit is None else bool(bindings.get("code_dirty", True))
    cases: list[dict[str, Any]] = []
    for priority in (1, 2, 3):
        for tid in TRACE_ORDER:
            meta = trace_meta[tid]
            for mid in PRIORITY_MODELS[priority]:
                model = roster["models"][mid]
                for aid in PRIORITY_ARCHS[priority]:
                    model_file, model_sha = _bound_file(bindings, "model_profiles", mid)
                    psla_file, psla_sha = _bound_file(bindings, "model_psla", mid)
                    arch_file, core_arch_sha = _bound_file(bindings, "architecture_profiles", aid)
                    cluster_file, cluster_sha = _bound_file(bindings, "cluster_profiles", f"{mid}:{aid}")
                    memory_file, memory_sha = _bound_file(bindings, "memory_system_profiles", aid)
                    ledger_file, ledger_sha = _bound_file(bindings, "residency_ledgers", f"{mid}:{aid}")
                    fabric_core_file, fabric_core_sha = _bound_file(bindings, "fabric_profiles", "common_fabric_v1")
                    case_id = f"{platform.lower()}-off-p{priority}-{mid.lower()}-{aid.lower()}-{tid.lower()}-q4"
                    case: dict[str, Any] = {
                        "case_id": case_id,
                        "priority": priority,
                        "model": {
                            "id": mid, "name": model["name"], "group": model["group"],
                            "repo": model["repo"], "precision": model["precision"],
                            "tp": model["tp"], "dp": model["dp"], "pp": model["pp"], "ep": model["ep"],
                            "approved_spec_file": str(model_roster_path), "approved_spec_sha256": roster_sha,
                            "approved_spec": model,
                            "profile_file": model_file, "profile_sha256": model_sha,
                            "revision": (bindings.get("model_revisions") or {}).get(mid),
                        },
                        "architecture": {
                            "id": aid, "platform": platform, "approved_spec_file": str(arch_catalog_path),
                            "approved_spec_sha256": arch_sha,
                            "spec": arch_catalog["architectures"][aid],
                            "profile_file": arch_file, "profile_sha256": core_arch_sha,
                        },
                        "fabric": {
                            "id": "common_fabric_v1", "spec": fabric,
                            "approved_spec_file": str(fabric_path), "approved_spec_sha256": fabric_sha,
                            "profile_file": fabric_core_file, "profile_sha256": fabric_core_sha,
                        },
                        "trace": {
                            "id": tid, "source_file": meta["source_path"],
                            "source_sha256": meta["source_sha256"],
                            "plan_file": meta["plan_path"], "plan_sha256": meta["plan_sha256"],
                            "plan_metadata_file": str(plans_dir / f"{tid}_q4_root_v1.jsonl.meta.json"),
                            "request_count": meta["request_count"],
                            "input_tokens": meta["input_tokens"], "output_tokens": meta["output_tokens"],
                            "max_total_tokens": meta["max_total_tokens"],
                            "source_t0_s": meta["source_t0_s"], "source_t_last_s": meta["source_t_last_s"],
                            "source_window_s": meta["source_window_s"],
                            "source_active_span_s": meta["source_active_span_s"],
                            "scale": meta["scale"], "arrival_window_s": meta["arrival_window_s"],
                            "arrival_last_s": meta["arrival_last_s"],
                            "session_count": meta["session_count"],
                            "order_preserved": True, "lengths_preserved": True,
                            "hashes_preserved": True,
                        },
                        "serving": {
                            "total_gpus": 8, "target_qps_node": 4, "open_loop": True,
                            "scheduler": "continuous_fcfs_decode_priority_nonstarving_prefill",
                            "kv_allocation_mode": "scheduled", "block_tokens": 16,
                            "max_context_tokens": 131072, "max_active_per_replica": 256,
                            "max_step_tokens": 8192, "chunked_prefill": True,
                            "prefix_cache": False, "ttl_s": None, "seed": 0,
                            "dp_assignment": "stable_sha256_session_root_else_request_id_v1",
                            "moe_routing": "uniform_topk_counter_based_by_request_token_layer_seed0",
                            "initial_state": "weights_prepositioned; zero active requests; empty KV/state/hot cache",
                            "drain_after_arrival_window": True,
                            "trace_timestamp_scale": None, "trace_target_qps": None,
                        },
                        "runtime": {
                            "model_psla_file": psla_file, "model_psla_sha256": psla_sha,
                            "cluster_file": cluster_file, "cluster_sha256": cluster_sha,
                            "memory_system_profile_file": memory_file,
                            "memory_system_profile_sha256": memory_sha,
                            "data_root": str((code_root / "tokensim-hbf" / "data").resolve()),
                            "latency_backend": "analytical" if aid in {"A0", "A1", "A2", "A3"} else "operator_table",
                            "latency_fallback": "analytical_only" if aid in {"A0", "A1", "A2", "A3"} else "table_first",
                            "operator_backend": None if aid in {"A0", "A1", "A2", "A3"} else "vllm",
                            "decode_attention_grouping": "ragged",
                        },
                        "recording": {
                            "id": "stream_complete_v1", "requests": "all_including_rejected_and_censored",
                            "steps": "all_compact", "operators": "all_aggregated_by_layer_shape_rank",
                            "memory_links": "all_cumulative_plus_fixed_time_windows",
                            "detailed_windows": ["first_arrival_segment", "first_high_batch_segment",
                                                 "first_spill_segment", "long_tail_request_segment"],
                            "arrival_phases": ["first_10_percent_of_arrival_window", "remaining_90_percent"],
                            "compression": "zstd_parquet", "logging_schema": "hbf-event-v1",
                        },
                        "required_observability": (
                            (bindings.get("observability_requirements") or {}).get(f"{mid}:{aid}")
                            if bindings and (bindings.get("observability_requirements") or {}).get(f"{mid}:{aid}")
                            else {"schema_version": "hbf-observability-v1",
                                  "status": "pending_core_events",
                                  "event_types": ["operator", "resource", "counter", "capability"],
                                  "operator_phases": ["prefill", "decode"],
                                  "resource_kinds": [], "tensor_classes": [],
                                  "counter_names": [], "required_capabilities": []}
                        ),
                        "tensor_residency_ledger": {"file": ledger_file, "sha256": ledger_sha},
                        "code": {"commit": commit, "dirty": dirty,
                                 "root": str(code_root.resolve())},
                        "capability": {"state": (bindings.get("capability") or {}).get(f"{mid}:{aid}", "pending_review"),
                                       "reason": "awaiting core model/storage path and tensor ledger review"},
                    }
                    capacity_binding = (bindings.get("capacity_review_files") or {}).get(case_id)
                    if capacity_binding:
                        case["expected_capacity_preflight"] = build_declaration(
                            case,
                            review_content_file=Path(capacity_binding["content_file"]),
                            published_review_file=Path(capacity_binding["published_file"]),
                        )
                    case["configuration_sha256"] = digest(case)
                    cases.append(case)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "campaign_id": "hbf_arch_v1",
        "phase": f"{platform.lower()}_prefix_off_v1",
        "prefix_followup": {"state": "required_pending", "paired_case_count": 128,
                            "requirements": ["KV", "recurrent_state", "convolution_state",
                                             "compressor_state", "indexer_state"]},
        "generation": {"method": "full_factorial_8x4x4", "platform": platform,
                       "priority_order": "P1_48_then_P2_48_then_P3_32",
                       "plan_rule": "scale=N/(7200*4)",
                       "manifest_kind": "formal_candidate" if bindings else "draft",
                       "model_roster_version": roster["schema_version"],
                       "model_roster_sha256": roster_sha},
        "cases": cases,
    }
    # A formal candidate always contains all 128 cells. Missing core support is
    # represented explicitly so the manager may approve a reviewed subset.
    errors = validate_manifest(manifest)
    if bindings:
        allowed = set(bindings.get("formal_candidates") or ())
        for case in cases:
            if case["case_id"] in allowed:
                errors.extend(f"{case['case_id']}: {error}" for error in
                              validate_case(case, formal=True))
    if errors:
        raise ValueError("manifest invalid:\n" + "\n".join(errors[:30]))
    return manifest


def audit_manifest_files(manifest: dict[str, Any], *, compare_source_rows: bool = True) -> dict[str, Any]:
    """Audit four unique plans and profile identities once, then all 128 case rows."""
    case_checks = []
    profile_checks: dict[str, str] = {}
    loaded_specs: dict[str, dict[str, Any]] = {}

    def check_file(path_value: str | None, expected_sha: str | None) -> None:
        if path_value is None:
            return
        if expected_sha is None:
            raise ValueError(f"{path_value}: missing expected SHA256")
        path = Path(path_value)
        if str(path) not in profile_checks:
            actual = sha256_file(path)
            if actual != expected_sha:
                raise ValueError(f"{path}: profile SHA256 mismatch")
            profile_checks[str(path)] = actual
        elif profile_checks[str(path)] != expected_sha:
            raise ValueError(f"{path}: inconsistent expected SHA256 across cases")

    for case in manifest["cases"]:
        case_checks.append({"case_id": case["case_id"], "configuration_sha256": case["configuration_sha256"],
                            "errors": validate_case(case), "capability_state": case["capability"]["state"]})
        model, arch, fabric = case["model"], case["architecture"], case["fabric"]
        for item in (model, arch, fabric):
            check_file(item.get("approved_spec_file"), item.get("approved_spec_sha256"))
            check_file(item.get("profile_file"), item.get("profile_sha256"))
            spec_file = item["approved_spec_file"]
            if spec_file not in loaded_specs:
                loaded_specs[spec_file] = _read(Path(spec_file))
        check_file(case["tensor_residency_ledger"].get("file"),
                   case["tensor_residency_ledger"].get("sha256"))
        check_file(case["runtime"].get("model_psla_file"),
                   case["runtime"].get("model_psla_sha256"))
        check_file(case["runtime"].get("cluster_file"),
                   case["runtime"].get("cluster_sha256"))
        check_file(case["runtime"].get("memory_system_profile_file"),
                   case["runtime"].get("memory_system_profile_sha256"))
        if model["approved_spec"] != loaded_specs[model["approved_spec_file"]]["models"][model["id"]]:
            raise ValueError(f"{case['case_id']}: model spec differs from approved roster")
        if arch["spec"] != loaded_specs[arch["approved_spec_file"]]["architectures"][arch["id"]]:
            raise ValueError(f"{case['case_id']}: architecture spec differs from approved catalog")
        if fabric["spec"] != loaded_specs[fabric["approved_spec_file"]]:
            raise ValueError(f"{case['case_id']}: fabric content differs from approved profile")
    traces: dict[str, Any] = {}
    for case in manifest["cases"]:
        trace = case["trace"]
        tid = trace["id"]
        if tid in traces:
            continue
        meta = _read(Path(trace["plan_metadata_file"]))
        if (meta["plan_sha256"], meta["source_sha256"], meta["request_count"],
            meta["input_tokens"], meta["output_tokens"]) != (
                trace["plan_sha256"], trace["source_sha256"], trace["request_count"],
                trace["input_tokens"], trace["output_tokens"]):
            raise ValueError(f"{tid}: plan metadata differs from case")
        if compare_source_rows:
            traces[tid] = audit_plan(Path(trace["source_file"]), Path(trace["plan_file"]), meta)
        else:
            if sha256_file(Path(trace["plan_file"])) != trace["plan_sha256"]:
                raise ValueError(f"{tid}: plan content hash mismatch")
            traces[tid] = {"trace_id": tid, "plan_sha256": trace["plan_sha256"],
                           "source_sha256": trace["source_sha256"],
                           "plan_sha256_verified": True, "source_row_compared_this_run": False}
    errors = validate_manifest(manifest) + [f"{c['case_id']}: {e}" for c in case_checks for e in c["errors"]]
    formal_ready_case_ids = [case["case_id"] for case in manifest["cases"]
                             if not validate_case(case, formal=True)]
    return {"schema_version": SCHEMA_VERSION, "manifest_canonical_sha256": digest(manifest),
            "case_count": len(case_checks), "priority_counts": {str(p): sum(c["priority"] == p for c in manifest["cases"])
                                                           for p in (1, 2, 3)},
            "traces": traces, "profiles": profile_checks, "case_checks": case_checks, "errors": errors,
            "valid_draft": not errors, "formal_ready_count": len(formal_ready_case_ids),
            "formal_ready_case_ids": formal_ready_case_ids,
            "formal_ready": len(formal_ready_case_ids) == 128 and not errors}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans-dir", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit-out", type=Path, required=True)
    parser.add_argument("--bindings", type=Path)
    parser.add_argument("--code-commit")
    parser.add_argument("--platform", choices=("B200", "H100"), default="B200")
    parser.add_argument("--skip-source-row-audit", action="store_true")
    args = parser.parse_args()
    bindings = _read(args.bindings) if args.bindings else None
    manifest = build_manifest(plans_dir=args.plans_dir, code_root=args.code_root,
                              source_dir=args.source_dir,
                              bindings=bindings, code_commit=args.code_commit,
                              platform=args.platform)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    audit = audit_manifest_files(manifest, compare_source_rows=not args.skip_source_row_audit)
    audit["manifest_file_sha256"] = sha256_file(args.out)
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"manifest_file": str(args.out), "manifest_file_sha256": sha256_file(args.out),
                      "manifest_canonical_sha256": audit["manifest_canonical_sha256"],
                      "case_count": audit["case_count"], "priority_counts": audit["priority_counts"],
                      "valid_draft": audit["valid_draft"], "formal_ready": audit["formal_ready"]}))


if __name__ == "__main__":
    main()
