"""Pending prefix-on pair identities and evidence-gated result comparison.

This module cannot authorize a run. Its template has a distinct schema that
the current formal queue rejects, and every on cell stays pending until the
core implements complete state snapshots and the manager reviews a new batch.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from .contracts.schema import digest, task_run_key, validate_manifest

TEMPLATE_VERSION = "hbf-prefix-on-paired-template-v1"
COMPARISON_VERSION = "hbf-prefix-pair-comparison-v1"
OFF_REFERENCE_PENDING = "reference_only_pending_authoritative_off_selection"
OFF_REFERENCE_APPROVED = "manager_selected_approved_off"
OFF_APPROVED_SELECTION_PENDING = "approved_batch_version_pending_manager_prefix_selection"
SNAPSHOT_PENDING = "pending_full_state_snapshot"
SNAPSHOT_SUPPORTED = "supported_full_state_snapshot"

# Conservative minimum state classes. Session1 must confirm the exact
# model-specific snapshot contract before any on case can become runnable.
SNAPSHOT_MINIMUM: dict[str, tuple[str, ...]] = {
    "M1": ("attention_kv", "gdn_recurrent_state", "convolution_state"),
    "M2": ("attention_kv", "gdn_recurrent_state", "convolution_state"),
    "M3": ("compressed_mla_kv", "kda_recurrent_state", "convolution_state"),
    "M4": ("gdn2_recurrent_state",),
    "M5": ("local_window_kv", "compressed_history", "indexer_cache",
           "compressor_partial_state", "candidate_selection_state"),
    "M6": ("local_window_kv", "source_owned_compressed_history", "indexer_cache",
           "compressor_partial_state", "candidate_selection_state",
           "engram_ngram_boundary_state"),
    "M7": ("compressed_mla_kv",),
    "M8": ("gqa_attention_kv",),
}

METRICS: dict[str, tuple[str, ...]] = {
    **{f"{kind}_{field}_s": (f"{kind}_s", field)
       for kind in ("ttft", "tpot", "e2e")
       for field in ("mean", "p50", "p90", "p99")},
    "output_tokens_per_arrival_window_s": ("output_tokens_per_arrival_window_s",),
    "output_tokens_per_overall_s": ("output_tokens_per_overall_s",),
}


def _read(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _atomic_new_json(path: Path, value: dict[str, Any]) -> None:
    path = Path(path)
    if path.exists() or path.with_suffix(path.suffix + ".tmp").exists():
        raise FileExistsError(f"output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _on_id(off_id: str) -> str:
    if off_id.count("-off-") != 1:
        raise ValueError(f"off case ID lacks one phase marker: {off_id}")
    return off_id.replace("-off-", "-on-", 1)


def _off_pair_identity(off: dict[str, Any], manifest_sha: str) -> dict[str, Any]:
    return {
        "reference_state": OFF_REFERENCE_PENDING,
        "manifest_file_sha256": manifest_sha,
        "case_id": off["case_id"],
        "configuration_sha256": off["configuration_sha256"],
        "code_commit": off["code"]["commit"],
        "plan_sha256": off["trace"]["plan_sha256"],
        "source_sha256": off["trace"]["source_sha256"],
        "trace_id": off["trace"]["id"],
        "run_key_if_formal": task_run_key(
            "formal", off["case_id"], manifest_sha,
            off["configuration_sha256"], off["code"]["commit"],
        ),
    }


def build_pending_template(off_manifest_file: Path) -> dict[str, Any]:
    """Create 128 non-runnable on cells from one immutable off reference.

    A future manager-selected off catalog can replace reference-only identities
    cell by cell. A reference here does not claim that the off case ran or won
    approval; that distinction stays explicit on every on cell.
    """
    off_manifest_file = Path(off_manifest_file)
    off = _read(off_manifest_file)
    errors = validate_manifest(off)
    if errors or off.get("phase") not in {"b200_prefix_off_v1", "h100_prefix_off_v1"}:
        raise ValueError("off reference is not a valid complete prefix-off manifest: "
                         + "; ".join(errors[:5]))
    off_sha = _sha(off_manifest_file)
    on_cases = []
    for source in off["cases"]:
        mid = source["model"]["id"]
        if mid not in SNAPSHOT_MINIMUM:
            raise ValueError(f"missing provisional snapshot state contract for {mid}")
        case = copy.deepcopy(source)
        case["case_id"] = _on_id(source["case_id"])
        case["serving"]["prefix_cache"] = True
        case["code"] = {"commit": None, "dirty": True, "root": None,
                        "state": "pending_full_snapshot_runtime_release"}
        case["runtime"]["binding_state"] = "reference_only_requires_on_release_rebind"
        case["capability"] = {"state": SNAPSHOT_PENDING,
                              "reason": "core has not proven complete model-specific state restore"}
        case["required_observability"]["status"] = "pending_prefix_restore_observability"
        case["prefix_restore"] = {
            "state": SNAPSHOT_PENDING,
            "model_contract_status": "pending_session1_confirmation",
            "required_state_classes_provisional": ["prefix_block_mapping", "reuse_token_boundary",
                                                   *SNAPSHOT_MINIMUM[mid]],
            "snapshot_capacity_bytes": None,
            "snapshot_write_read_cost": None,
            "snapshot_cost_evidence_sha256": None,
            "restore_boundary_evidence_sha256": None,
            "manager_review_id": None,
        }
        case["paired_off"] = _off_pair_identity(source, off_sha)
        case["configuration_sha256"] = digest({k: v for k, v in case.items()
                                                if k != "configuration_sha256"})
        on_cases.append(case)
    result = {
        "schema_version": TEMPLATE_VERSION,
        "campaign_id": off["campaign_id"],
        "phase": off["phase"].replace("_prefix_off_v1", "_prefix_on_pending_v1"),
        "source_off_manifest_file_sha256": off_sha,
        "off_reference_status": OFF_REFERENCE_PENDING,
        "generation": {"method": "one_to_one_copy_from_valid_128_off_reference",
                       "off_case_count": 128,
                       "authoritative_off_selection": "pending_manager_cell_binding",
                       "full_state_snapshot": "pending_core_implementation"},
        "formal_ready_case_ids": [],
        "cases": on_cases,
    }
    problems = validate_template(result, off, off_sha)
    if problems:
        raise ValueError("constructed pending template invalid: " + "; ".join(problems[:5]))
    return result


def _approved_prefix_profile_difference(
    review: dict[str, Any] | None, *, field: str,
    old: Any, new: Any, on_id: str, off_sha: str,
    on_sha: str | None, architecture_spec_sha: str,
) -> bool:
    """Permit only an exact manager-recorded prefix-specific SHA change."""
    if old == new:
        return True
    if not isinstance(review, dict) or not on_sha:
        return False
    pair = (review.get("approved_differences") or {}).get(field)
    return (
        review.get("status") == "approved"
        and review.get("reviewer") == "manager"
        and review.get("off_manifest_file_sha256") == off_sha
        and review.get("on_manifest_file_sha256") == on_sha
        and review.get("on_case_id") == on_id
        and review.get("unchanged_architecture_spec_sha256") == architecture_spec_sha
        and pair == {"off": old, "on": new}
        and review.get("scope") == "prefix_specific_profile_or_ledger_only"
    )


def validate_pair_identity(on: dict[str, Any], off: dict[str, Any], off_sha: str,
                           *, profile_review: dict[str, Any] | None = None,
                           on_manifest_sha: str | None = None) -> list[str]:
    """Check science controls and exact off provenance for one pair."""
    errors = []
    if on.get("case_id") != _on_id(off["case_id"]):
        errors.append("on/off case ID mapping differs")
    if on.get("priority") != off.get("priority"):
        errors.append("priority differs from paired prefix-off case")
    for field in ("trace",):
        if on.get(field) != off.get(field):
            errors.append(f"{field} differs from paired prefix-off case")
    # Physical/model controls remain exact. A prefix-specific profile or
    # ledger SHA may change only under a review bound to both manifests/case.
    architecture_spec_sha = digest((off.get("architecture") or {}).get("spec"))
    for field in ("model", "fabric"):
        old_item = {k: v for k, v in (off.get(field) or {}).items()
                    if k not in {"profile_file", "approved_spec_file"}}
        new_item = {k: v for k, v in (on.get(field) or {}).items()
                    if k not in {"profile_file", "approved_spec_file"}}
        if new_item != old_item:
            errors.append(f"{field} structure/precision/profile SHA differs")
    old_arch = {k: v for k, v in (off.get("architecture") or {}).items()
                if k not in {"profile_file", "approved_spec_file", "profile_sha256"}}
    new_arch = {k: v for k, v in (on.get("architecture") or {}).items()
                if k not in {"profile_file", "approved_spec_file", "profile_sha256"}}
    if old_arch != new_arch:
        errors.append("architecture physical capacity/bandwidth/spec differs")
    elif not _approved_prefix_profile_difference(
        profile_review, field="architecture.profile_sha256",
        old=(off.get("architecture") or {}).get("profile_sha256"),
        new=(on.get("architecture") or {}).get("profile_sha256"),
        on_id=on["case_id"], off_sha=off_sha, on_sha=on_manifest_sha,
        architecture_spec_sha=architecture_spec_sha,
    ):
        errors.append("architecture profile SHA differs without exact prefix review")
    if not _approved_prefix_profile_difference(
        profile_review, field="tensor_residency_ledger.sha256",
        old=(off.get("tensor_residency_ledger") or {}).get("sha256"),
        new=(on.get("tensor_residency_ledger") or {}).get("sha256"),
        on_id=on["case_id"], off_sha=off_sha, on_sha=on_manifest_sha,
        architecture_spec_sha=architecture_spec_sha,
    ):
        errors.append("tensor residency ledger SHA differs without exact prefix review")
    if any((on.get("recording") or {}).get(k) != value
           for k, value in (off.get("recording") or {}).items()):
        errors.append("stable recording controls differ")
    serving = copy.deepcopy(off["serving"])
    serving["prefix_cache"] = True
    if on.get("serving") != serving:
        errors.append("serving controls other than prefix_cache differ")
    relocated = {"model_psla_file", "cluster_file", "memory_system_profile_file",
                 "data_root", "binding_state"}
    reviewable = {"cluster_sha256", "memory_system_profile_sha256"}
    old_runtime = {k: v for k, v in off["runtime"].items()
                   if k not in relocated | reviewable}
    new_runtime = {k: v for k, v in (on.get("runtime") or {}).items()
                   if k not in relocated | reviewable}
    if new_runtime != old_runtime:
        errors.append("runtime settings/model-PSLA SHA differ from reference")
    for key in sorted(reviewable):
        if not _approved_prefix_profile_difference(
            profile_review, field=f"runtime.{key}",
            old=off["runtime"].get(key), new=(on.get("runtime") or {}).get(key),
            on_id=on["case_id"], off_sha=off_sha, on_sha=on_manifest_sha,
            architecture_spec_sha=architecture_spec_sha,
        ):
            errors.append(f"runtime.{key} differs without exact prefix review")
    pair = on.get("paired_off") or {}
    expected = _off_pair_identity(off, off_sha)
    for field in ("manifest_file_sha256", "case_id", "configuration_sha256",
                  "code_commit", "plan_sha256", "source_sha256", "trace_id",
                  "run_key_if_formal"):
        if pair.get(field) != expected[field]:
            errors.append(f"paired_off.{field} identity differs")
    if pair.get("reference_state") not in {OFF_REFERENCE_PENDING, OFF_REFERENCE_APPROVED,
                                             OFF_APPROVED_SELECTION_PENDING}:
        errors.append("paired_off.reference_state unknown")
    if on.get("configuration_sha256") != digest({k: v for k, v in on.items()
                                                  if k != "configuration_sha256"}):
        errors.append("on configuration hash invalid")
    restore = on.get("prefix_restore") or {}
    expected_min = {"prefix_block_mapping", "reuse_token_boundary",
                    *SNAPSHOT_MINIMUM[off["model"]["id"]]}
    if not expected_min <= set(restore.get("required_state_classes_provisional") or ()):
        errors.append("model-specific snapshot state classes incomplete")
    return errors


def validate_template(on: dict[str, Any], off: dict[str, Any], off_sha: str) -> list[str]:
    errors = []
    if (on.get("schema_version") != TEMPLATE_VERSION
            or on.get("phase") != off.get("phase", "").replace(
                "_prefix_off_v1", "_prefix_on_pending_v1")
            or on.get("campaign_id") != off.get("campaign_id")
            or on.get("source_off_manifest_file_sha256") != off_sha
            or on.get("formal_ready_case_ids") != []):
        errors.append("pending prefix-on template header/formal gate differs")
    off_cases, on_cases = off.get("cases") or [], on.get("cases") or []
    if len(off_cases) != 128 or len(on_cases) != 128:
        return errors + ["one-to-one template needs 128 off and 128 on cases"]
    if len({case.get("case_id") for case in on_cases}) != 128:
        errors.append("on case IDs repeat")
    for old, new in zip(off_cases, on_cases):
        errors.extend(f"{new.get('case_id')}: {message}" for message in
                      validate_pair_identity(new, old, off_sha))
        if (new.get("capability", {}).get("state") != SNAPSHOT_PENDING
                or new.get("prefix_restore", {}).get("state") != SNAPSHOT_PENDING
                or new.get("code", {}).get("commit") is not None):
            errors.append(f"{new.get('case_id')}: pending on case became runnable")
    return errors


def _metric(metrics: dict[str, Any] | None, path: tuple[str, ...]):
    value: Any = metrics
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return (float(value) if isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)) else None)


def _metrics(off: dict[str, Any], on: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for label, path in METRICS.items():
        a, b = _metric(off, path), _metric(on, path)
        if a is None or b is None:
            result[label] = {"state": "not_modeled", "reason": "metric absent or nonfinite",
                             "off": a, "on": b}
        elif a == 0:
            result[label] = {"state": "not_modeled", "reason": "zero off denominator",
                             "off": a, "on": b}
        else:
            result[label] = {"state": "comparable", "off": a, "on": b,
                             "delta_on_minus_off": b - a, "ratio_on_over_off": b / a}
    return result


def _code_equivalent(review: dict[str, Any] | None, *, on_id: str,
                     off_sha: str, on_sha: str, off_commit: str, on_commit: str) -> bool:
    if off_commit == on_commit:
        return True
    if not isinstance(review, dict):
        return False
    return (review.get("status") == "approved" and review.get("reviewer") == "manager"
            and review.get("off_manifest_file_sha256") == off_sha
            and review.get("on_manifest_file_sha256") == on_sha
            and review.get("off_code_commit") == off_commit
            and review.get("on_code_commit") == on_commit
            and on_id in (review.get("allowed_on_case_ids") or ()))


def _snapshot_ready(case: dict[str, Any]) -> bool:
    restore = case.get("prefix_restore") or {}
    def evidence(value: Any) -> bool:
        return (isinstance(value, str) and len(value) == 64
                and all(char in "0123456789abcdef" for char in value))
    return (case.get("capability", {}).get("state") == "supported"
            and restore.get("state") == SNAPSHOT_SUPPORTED
            and restore.get("model_contract_status") == "manager_approved"
            and isinstance(restore.get("manager_review_id"), str)
            and bool(restore["manager_review_id"])
            and evidence(restore.get("restore_boundary_evidence_sha256"))
            and evidence(restore.get("snapshot_cost_evidence_sha256")))


def compare_paired_results(*, off_manifest_file: Path, on_manifest_file: Path,
                           off_inventory: dict[str, Any] | None = None,
                           on_inventory: dict[str, Any] | None = None,
                           code_equivalence_review: dict[str, Any] | None = None,
                           prefix_profile_reviews: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Compare reviewed identical metrics only after state and code gates pass."""
    off_file, on_file = Path(off_manifest_file), Path(on_manifest_file)
    off, on = _read(off_file), _read(on_file)
    off_sha, on_sha = _sha(off_file), _sha(on_file)
    problems = validate_manifest(off)
    if problems or on.get("schema_version") != TEMPLATE_VERSION or len(on.get("cases") or ()) != 128:
        raise ValueError("prefix pair manifests invalid: " + "; ".join(problems[:5]))
    if on.get("source_off_manifest_file_sha256") != off_sha:
        raise ValueError("on manifest names a different off manifest")
    for old, new in zip(off["cases"], on["cases"]):
        problems = validate_pair_identity(
            new, old, off_sha,
            profile_review=(prefix_profile_reviews or {}).get(new["case_id"]),
            on_manifest_sha=on_sha,
        )
        if problems:
            raise ValueError(f"{new.get('case_id')}: " + "; ".join(problems[:5]))
    for inventory, expected in ((off_inventory, off_sha), (on_inventory, on_sha)):
        if inventory is not None and inventory.get("manifest_file_sha256") != expected:
            raise ValueError("result inventory manifest SHA differs from paired manifest")
    off_rows = {row["case_id"]: row for row in (off_inventory or {}).get("cells", ())}
    on_rows = {row["case_id"]: row for row in (on_inventory or {}).get("cells", ())}
    if (len(off_rows) != len((off_inventory or {}).get("cells", ()))
            or len(on_rows) != len((on_inventory or {}).get("cells", ()))):
        raise ValueError("result inventory repeats a case ID")
    comparisons = []
    for old, new in zip(off["cases"], on["cases"]):
        oid, nid = old["case_id"], new["case_id"]
        entry = {"off_case_id": oid, "on_case_id": nid,
                 "model": old["model"]["id"], "architecture": old["architecture"]["id"],
                 "trace": old["trace"]["id"], "metrics": None}
        if new["paired_off"]["reference_state"] != OFF_REFERENCE_APPROVED:
            entry["state"] = "pending_authoritative_off_binding"
        elif not _snapshot_ready(new):
            entry["state"] = SNAPSHOT_PENDING
        elif not new.get("code", {}).get("commit"):
            entry["state"] = "pending_on_code_identity"
        else:
            a, b = off_rows.get(oid), on_rows.get(nid)
            if not a or not b or a.get("state") != "reviewed_succeeded" or b.get("state") != "reviewed_succeeded":
                entry["state"] = "incomplete_or_unreviewed_pair"
            else:
                off_key = task_run_key("formal", oid, off_sha,
                                       old["configuration_sha256"], old["code"]["commit"])
                on_key = task_run_key("formal", nid, on_sha,
                                      new["configuration_sha256"], new["code"]["commit"])
                if a.get("run_key") != off_key or b.get("run_key") != on_key:
                    entry["state"] = "result_provenance_mismatch"
                elif not _code_equivalent(code_equivalence_review, on_id=nid,
                                          off_sha=off_sha, on_sha=on_sha,
                                          off_commit=old["code"]["commit"],
                                          on_commit=new["code"]["commit"]):
                    entry["state"] = "incompatible_code_without_manager_equivalence"
                else:
                    values = _metrics(a.get("metrics"), b.get("metrics"))
                    modeled = sum(item["state"] == "comparable" for item in values.values())
                    entry["metrics"] = values
                    entry["state"] = ("not_modeled" if modeled == 0 else
                                      "comparable" if modeled == len(values) else
                                      "comparable_with_not_modeled_metrics")
        if entry["metrics"] is None:
            entry["metrics"] = {label: {"state": "not_modeled", "reason": entry["state"]}
                                for label in METRICS}
        comparisons.append(entry)
    return {"schema_version": COMPARISON_VERSION,
            "off_manifest_file_sha256": off_sha,
            "on_manifest_file_sha256": on_sha,
            "case_count": 128,
            "comparisons": comparisons,
            "evidence_scope": "reviewed paired predictions only; no hardware accuracy claim"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--off-manifest", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    compare = sub.add_parser("compare")
    compare.add_argument("--off-manifest", type=Path, required=True)
    compare.add_argument("--on-manifest", type=Path, required=True)
    compare.add_argument("--off-inventory", type=Path)
    compare.add_argument("--on-inventory", type=Path)
    compare.add_argument("--code-equivalence-review", type=Path)
    compare.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        output = build_pending_template(args.off_manifest)
    else:
        output = compare_paired_results(
            off_manifest_file=args.off_manifest, on_manifest_file=args.on_manifest,
            off_inventory=_read(args.off_inventory) if args.off_inventory else None,
            on_inventory=_read(args.on_inventory) if args.on_inventory else None,
            code_equivalence_review=(_read(args.code_equivalence_review)
                                     if args.code_equivalence_review else None),
        )
    _atomic_new_json(args.out, output)
    print(json.dumps({"file": str(args.out), "schema_version": output["schema_version"],
                      "case_count": 128}, sort_keys=True))


if __name__ == "__main__":
    main()
