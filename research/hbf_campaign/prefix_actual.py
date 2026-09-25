"""Actual approved prefix-off identity selection for a pending paired on phase.

The live inventory is an identity snapshot, not a manager prefix-pair approval.
Every selected off case is checked against its frozen manifest and approval.
The produced on template remains a distinct non-runnable schema.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from .contracts.schema import (ARCHITECTURES, MODEL_TP_DP, TRACES, digest,
                               expected_priority, task_run_key, validate_manifest)
from .prefix_pair import (METRICS, OFF_APPROVED_SELECTION_PENDING, OFF_REFERENCE_APPROVED,
                          SNAPSHOT_MINIMUM, SNAPSHOT_PENDING, _code_equivalent,
                          _metrics, _off_pair_identity, _on_id, _snapshot_ready,
                          validate_pair_identity)
from .run_case import approval_errors

ACTUAL_TEMPLATE_VERSION = "hbf-prefix-on-paired-actual-off-v1"
INVENTORY_VERSION = "hbf-current-approved-off-inventory-v1"
POLICY_COMPARISON_SCOPE = "whole_prefix_serving_strategy_on_vs_off_not_isolated_prefix_hit"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_current_approved_off_sources(
    *, inventory_file: Path, manifest_dir: Path, approval_dir: Path,
    platform: str = "B200",
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Resolve all 128 current case IDs to their exact approved releases.

    Historic superseded run keys are excluded by the captured inventory.
    The caller must still obtain manager approval of this selection before
    treating any pair as scientifically comparable.
    """
    if platform not in {"B200", "H100"}:
        raise ValueError("prefix-off selection platform must be B200 or H100")
    inventory_file = Path(inventory_file)
    inventory = _read(inventory_file)
    if inventory.get("platform", platform) != platform:
        raise ValueError("off inventory platform differs from requested platform")
    rows = inventory.get("current_cases") or []
    if (inventory.get("schema_version") != INVENTORY_VERSION
            or inventory.get("status") != "identity_inventory_pending_manager_prefix_selection_review"
            or inventory.get("errors") or len(rows) != 128
            or inventory.get("current_logical_case_count") != 128):
        raise ValueError("current approved off inventory is incomplete or unreviewed")
    expected = {
        f"{platform.lower()}-off-p{expected_priority(mid, aid)}-{mid.lower()}-{aid.lower()}-{tid.lower()}-q4"
        for mid in MODEL_TP_DP for aid in ARCHITECTURES for tid in TRACES
    }
    if {row.get("case_id") for row in rows} != expected:
        raise ValueError("off inventory does not cover each 8x4x4 logical cell exactly once")
    if len({row["case_id"] for row in rows}) != 128:
        raise ValueError("off inventory duplicates a case ID")
    manifest_cache: dict[str, tuple[dict[str, Any], str]] = {}
    approval_cache: dict[str, tuple[dict[str, Any], str]] = {}
    sources: dict[str, dict[str, Any]] = {}
    for entry in rows:
        cid = entry["case_id"]
        manifest_file = Path(manifest_dir) / Path(entry["manifest_file"]).name
        approval_file = Path(approval_dir) / Path(entry["approval_file"]).name
        if str(manifest_file) not in manifest_cache:
            manifest = _read(manifest_file)
            manifest_sha = _sha(manifest_file)
            problems = validate_manifest(manifest)
            if problems or manifest.get("phase") != f"{platform.lower()}_prefix_off_v1":
                raise ValueError(f"{manifest_file}: invalid approved off manifest: {problems[:3]}")
            manifest_cache[str(manifest_file)] = manifest, manifest_sha
        if str(approval_file) not in approval_cache:
            approval_cache[str(approval_file)] = _read(approval_file), _sha(approval_file)
        manifest, manifest_sha = manifest_cache[str(manifest_file)]
        approval, approval_sha = approval_cache[str(approval_file)]
        if (manifest_sha != entry["manifest_file_sha256"]
                or approval_sha != entry["approval_file_sha256"]
                or approval.get("status") != "approved"
                or approval.get("reviewer") != "manager"
                or approval.get("approval_id") != entry["approval_id"]
                or cid not in (approval.get("allowed_case_ids") or ())):
            raise ValueError(f"{cid}: approved off manifest/approval identity differs")
        matches = [case for case in manifest["cases"] if case["case_id"] == cid]
        if len(matches) != 1:
            raise ValueError(f"{cid}: off case absent or repeated in approved manifest")
        case = matches[0]
        if approval_errors(manifest, case, approval, manifest_sha):
            raise ValueError(f"{cid}: frozen approval contract differs")
        actual_run_key = task_run_key("formal", cid, manifest_sha,
                                      case["configuration_sha256"],
                                      case["code"]["commit"])
        if (case["model"]["id"] != entry["model"]
                or case["architecture"]["id"] != entry["architecture"]
                or case["trace"]["id"] != entry["trace"]
                or case["priority"] != entry["priority"]
                or case["code"]["commit"] != entry["code_commit"]
                or case["configuration_sha256"] != entry["configuration_sha256"]
                or case["trace"]["plan_sha256"] != entry["plan_sha256"]
                or case["trace"]["source_sha256"] != entry["source_sha256"]
                or actual_run_key != entry["run_key"]
                or entry["task_state"] in {"blocked", "superseded_unstarted"}):
            raise ValueError(f"{cid}: current approved off case/run identity differs")
        sources[cid] = {"case": case, "manifest_sha256": manifest_sha,
                        "approval_sha256": approval_sha,
                        "approval_id": approval["approval_id"],
                        "run_key": actual_run_key,
                        "batch_index": entry["batch_index"],
                        "task_state_at_capture": entry["task_state"]}
    return inventory, sources


def build_actual_pending_template(
    *, inventory_file: Path, manifest_dir: Path, approval_dir: Path,
    selection_review_file: Path | None = None, platform: str = "B200",
) -> dict[str, Any]:
    inventory, sources = load_current_approved_off_sources(
        inventory_file=inventory_file, manifest_dir=manifest_dir,
        approval_dir=approval_dir, platform=platform,
    )
    selection_review = _read(Path(selection_review_file)) if selection_review_file else None
    if selection_review is not None:
        if (selection_review.get("status") != "approved"
                or selection_review.get("reviewer") != "manager"
                or selection_review.get("inventory_file_sha256") != _sha(Path(inventory_file))
                or selection_review.get("registry_sha256") != inventory["batch_registry_sha256"]
                or selection_review.get("selected_case_count") != 128
                or set(selection_review.get("allowed_case_ids") or ()) != set(sources)
                or not selection_review.get("review_id")):
            raise ValueError("manager off selection review does not bind exact 128-case inventory")
    cells = []
    for cid in sorted(sources):
        selected = sources[cid]
        off, off_sha = selected["case"], selected["manifest_sha256"]
        mid = off["model"]["id"]
        case = copy.deepcopy(off)
        case["case_id"] = _on_id(cid)
        case["serving"]["prefix_cache"] = True
        case["code"] = {"commit": None, "dirty": True, "root": None,
                        "state": "pending_full_snapshot_runtime_release"}
        case["runtime"]["binding_state"] = "actual_off_selected_requires_on_release_rebind"
        case["capability"] = {
            "state": SNAPSHOT_PENDING,
            "reason": "complete prefix state lifetime/cost/restore proof and manager on approval pending",
        }
        case["required_observability"]["status"] = "pending_prefix_restore_observability"
        case["prefix_restore"] = {
            "state": SNAPSHOT_PENDING,
            "model_contract_status": "pending_session1_confirmation",
            "required_state_classes_provisional": [
                "prefix_block_mapping", "reuse_token_boundary", *SNAPSHOT_MINIMUM[mid],
            ],
            "snapshot_capacity_bytes": None,
            "snapshot_write_read_cost": None,
            "snapshot_cost_evidence_sha256": None,
            "restore_boundary_evidence_sha256": None,
            "manager_review_id": None,
        }
        pair = _off_pair_identity(off, off_sha)
        pair.update({
            "reference_state": (OFF_REFERENCE_APPROVED if selection_review
                                else OFF_APPROVED_SELECTION_PENDING),
            "selection_review_id": selection_review["review_id"] if selection_review else None,
            "selection_review_file_sha256": (
                _sha(Path(selection_review_file)) if selection_review_file else None
            ),
            "approval_file_sha256": selected["approval_sha256"],
            "approval_id": selected["approval_id"],
            "base_off_ledger_sha256": off["tensor_residency_ledger"]["sha256"],
            "batch_index": selected["batch_index"],
            "task_state_at_capture": selected["task_state_at_capture"],
        })
        case["paired_off"] = pair
        case["configuration_sha256"] = digest({
            key: value for key, value in case.items()
            if key != "configuration_sha256"
        })
        cells.append(case)
    template = {
        "schema_version": ACTUAL_TEMPLATE_VERSION,
        "campaign_id": "hbf_arch_v1",
        "phase": f"{platform.lower()}_prefix_on_pending_actual_off_v1",
        "source_off_inventory_file_sha256": _sha(Path(inventory_file)),
        "off_batch_registry_sha256_at_capture": inventory["batch_registry_sha256"],
        "off_selection_status": ("manager_selected_approved_off" if selection_review
                                 else "pending_manager_prefix_pair_selection_review"),
        "off_selection_review_id": selection_review["review_id"] if selection_review else None,
        "off_selection_review_file_sha256": (
            _sha(Path(selection_review_file)) if selection_review_file else None
        ),
        "comparison_interpretation": POLICY_COMPARISON_SCOPE,
        "generation": {
            "method": "one_to_one_from_exact_current_approved_off_runkeys",
            "selected_off_case_count": 128,
            "selected_off_manifest_count": len({x["manifest_sha256"] for x in sources.values()}),
            "full_state_snapshot": "pending_core_lifetime_and_cost_review",
        },
        "formal_ready_case_ids": [],
        "cases": cells,
    }
    problems = validate_actual_template(
        template, sources, _sha(Path(inventory_file)),
        selection_review=selection_review,
        selection_review_sha=(_sha(Path(selection_review_file))
                              if selection_review_file else None),
    )
    if problems:
        raise ValueError("actual-off pending template invalid: " + "; ".join(problems[:5]))
    return template


def validate_actual_template(
    template: dict[str, Any], sources: dict[str, dict[str, Any]],
    inventory_sha: str, *, selection_review: dict[str, Any] | None = None,
    selection_review_sha: str | None = None, allow_bound_on: bool = False,
    on_manifest_sha: str | None = None,
    profile_reviews: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    errors = []
    cases = template.get("cases") or []
    if (template.get("schema_version") != ACTUAL_TEMPLATE_VERSION
            or template.get("source_off_inventory_file_sha256") != inventory_sha
            or template.get("comparison_interpretation") != POLICY_COMPARISON_SCOPE
            or template.get("off_selection_status") != (
                "manager_selected_approved_off" if selection_review
                else "pending_manager_prefix_pair_selection_review")
            or template.get("off_selection_review_id") != (
                selection_review.get("review_id") if selection_review else None)
            or template.get("off_selection_review_file_sha256") != selection_review_sha
            or (not allow_bound_on and template.get("formal_ready_case_ids") != [])
            or len(cases) != 128
            or len({case.get("case_id") for case in cases}) != 128):
        errors.append("actual-off pending template header/topology/formal gate differs")
    seen = set()
    for on in cases:
        cid = on.get("paired_off", {}).get("case_id")
        selected = sources.get(cid)
        if selected is None or cid in seen:
            errors.append(f"{on.get('case_id')}: source off case absent/repeated")
            continue
        seen.add(cid)
        off, off_sha = selected["case"], selected["manifest_sha256"]
        pair = on["paired_off"]
        errors.extend(f"{on['case_id']}: {problem}" for problem in
                      validate_pair_identity(
                          on, off, off_sha,
                          profile_review=(profile_reviews or {}).get(on["case_id"]),
                          on_manifest_sha=on_manifest_sha,
                      ))
        if (pair.get("reference_state") != (
                OFF_REFERENCE_APPROVED if selection_review
                else OFF_APPROVED_SELECTION_PENDING)
                or pair.get("selection_review_id") != (
                    selection_review.get("review_id") if selection_review else None)
                or pair.get("selection_review_file_sha256") != selection_review_sha
                or pair.get("approval_file_sha256") != selected["approval_sha256"]
                or pair.get("approval_id") != selected["approval_id"]
                or pair.get("base_off_ledger_sha256")
                   != off["tensor_residency_ledger"]["sha256"]
                or pair.get("run_key_if_formal") != selected["run_key"]):
            errors.append(f"{on['case_id']}: selected off identity differs")
        if (not allow_bound_on
                and (on.get("capability", {}).get("state") != SNAPSHOT_PENDING
                     or on.get("code", {}).get("commit") is not None
                     or on.get("prefix_restore", {}).get("state") != SNAPSHOT_PENDING)):
            errors.append(f"{on['case_id']}: pending on gate differs")
    if seen != set(sources):
        errors.append("actual off sources not covered one-to-one")
    return errors


def compare_actual_paired_results(
    *, off_inventory_file: Path, on_manifest_file: Path,
    manifest_dir: Path, approval_dir: Path, selection_review_file: Path,
    off_results: dict[str, Any] | None = None,
    on_results: dict[str, Any] | None = None,
    code_equivalence_reviews: dict[str, dict[str, Any]] | None = None,
    profile_reviews: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare the whole prefix-serving policy only after per-cell review."""
    inventory_file = Path(off_inventory_file)
    inventory = _read(inventory_file)
    platform = inventory.get("platform", "B200")
    inventory, sources = load_current_approved_off_sources(
        inventory_file=inventory_file, manifest_dir=manifest_dir,
        approval_dir=approval_dir, platform=platform,
    )
    selection_file = Path(selection_review_file)
    selection = _read(selection_file)
    inventory_sha = _sha(inventory_file)
    selection_sha = _sha(selection_file)
    if (selection.get("status") != "approved"
            or selection.get("reviewer") != "manager"
            or selection.get("inventory_file_sha256") != inventory_sha
            or selection.get("registry_sha256") != inventory["batch_registry_sha256"]
            or set(selection.get("allowed_case_ids") or ()) != set(sources)):
        raise ValueError("manager off selection review differs from actual 128 off sources")
    on_file = Path(on_manifest_file)
    on, on_sha = _read(on_file), _sha(on_file)
    from .prefix_formal import PREFIX_ON_SCHEMA_VERSION, validate_prefix_on_manifest
    formal_on = on.get("schema_version") == PREFIX_ON_SCHEMA_VERSION
    profile_pending: set[str] = set()
    if formal_on:
        problems = validate_prefix_on_manifest(on)
        if (on.get("source_off_inventory_file_sha256") != inventory_sha
                or on.get("off_selection_review_file_sha256") != selection_sha
                or len(on.get("cases") or ()) != 128):
            problems.append("formal on manifest names a different off selection")
        for case in on.get("cases") or ():
            pair = case.get("paired_off") or {}
            selected = sources.get(pair.get("case_id"))
            if selected is None:
                problems.append(f"{case.get('case_id')}: actual off source absent")
                continue
            if (pair.get("selection_review_id") != selection.get("review_id")
                    or pair.get("selection_review_file_sha256") != selection_sha
                    or pair.get("approval_file_sha256") != selected["approval_sha256"]
                    or pair.get("base_off_ledger_sha256")
                       != selected["case"]["tensor_residency_ledger"]["sha256"]):
                problems.append(f"{case.get('case_id')}: selected off approval/ledger differs")
            identity_errors = validate_pair_identity(
                case, selected["case"], selected["manifest_sha256"],
                profile_review=(profile_reviews or {}).get(case["case_id"]),
                on_manifest_sha=on_sha,
            )
            if identity_errors and profile_reviews is None and all(
                "without exact prefix review" in message for message in identity_errors
            ):
                profile_pending.add(case["case_id"])
            else:
                problems.extend(f"{case['case_id']}: {message}"
                                for message in identity_errors)
    else:
        problems = validate_actual_template(
            on, sources, inventory_sha, selection_review=selection,
            selection_review_sha=selection_sha, allow_bound_on=True,
            on_manifest_sha=on_sha, profile_reviews=profile_reviews,
        )
    if problems:
        raise ValueError("actual off/on pair identity invalid: " + "; ".join(problems[:5]))
    ready_ids = set(on.get("formal_ready_case_ids") or ()) if formal_on else None

    def rows_by_id(inventory_result: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
        rows = (inventory_result or {}).get("cells") or []
        mapped = {row["case_id"]: row for row in rows}
        if len(mapped) != len(rows):
            raise ValueError("result inventory repeats a case ID")
        return mapped

    off_rows, on_rows = rows_by_id(off_results), rows_by_id(on_results)
    comparisons = []
    for case in on["cases"]:
        pair = case["paired_off"]
        selected = sources[pair["case_id"]]
        old, old_sha = selected["case"], selected["manifest_sha256"]
        on_id, off_id = case["case_id"], old["case_id"]
        item = {
            "off_case_id": off_id, "on_case_id": on_id,
            "off_manifest_file_sha256": old_sha,
            "off_run_key": selected["run_key"],
            "model": old["model"]["id"],
            "architecture": old["architecture"]["id"],
            "trace": old["trace"]["id"], "metrics": None,
            "metric_qualification": {
                "energy": "not_comparable_without_off_to_on_scale_byte_utilization_review",
                "tensor_class_resource_read_busy_queue":
                    "not_compared_without_per_off_version_weight_wave_attribution_review",
                "comparison_interpretation": POLICY_COMPARISON_SCOPE,
            },
        }
        if pair["reference_state"] != OFF_REFERENCE_APPROVED:
            item["state"] = "pending_manager_off_selection"
        elif formal_on and on_id not in ready_ids:
            item["state"] = "pending_manager_on_case_approval"
        elif on_id in profile_pending:
            item["state"] = "pending_manager_profile_delta_review"
        elif not _snapshot_ready(case):
            item["state"] = SNAPSHOT_PENDING
        elif not case.get("code", {}).get("commit"):
            item["state"] = "pending_on_code_identity"
        else:
            off_result, on_result = off_rows.get(off_id), on_rows.get(on_id)
            on_key = task_run_key(
                "formal", on_id, on_sha,
                case["configuration_sha256"], case["code"]["commit"],
            )
            if (off_result and on_result
                    and off_result.get("state") == on_result.get("state") == "reviewed_capacity_limited"):
                if (off_result.get("manifest_file_sha256") != old_sha
                        or on_result.get("manifest_file_sha256") != on_sha
                        or off_result.get("run_key") != selected["run_key"]
                        or on_result.get("run_key") != on_key):
                    item["state"] = "result_provenance_mismatch"
                else:
                    item["state"] = "capacity_infeasible_pair"
            elif (not off_result or not on_result
                    or off_result.get("state") != "reviewed_succeeded"
                    or on_result.get("state") != "reviewed_succeeded"):
                item["state"] = "incomplete_or_unreviewed_pair"
            else:
                if (off_result.get("manifest_file_sha256") != old_sha
                        or on_result.get("manifest_file_sha256") != on_sha
                        or off_result.get("run_key") != selected["run_key"]
                        or on_result.get("run_key") != on_key):
                    item["state"] = "result_provenance_mismatch"
                elif not _code_equivalent(
                    (code_equivalence_reviews or {}).get(on_id),
                    on_id=on_id, off_sha=old_sha, on_sha=on_sha,
                    off_commit=old["code"]["commit"],
                    on_commit=case["code"]["commit"],
                ):
                    item["state"] = "incompatible_code_without_manager_equivalence"
                else:
                    values = _metrics(
                        off_result.get("metrics"), on_result.get("metrics")
                    )
                    modeled = sum(
                        value["state"] == "comparable" for value in values.values()
                    )
                    item["metrics"] = values
                    item["state"] = (
                        "not_modeled" if modeled == 0 else
                        "comparable" if modeled == len(values) else
                        "comparable_with_not_modeled_metrics"
                    )
        if item["metrics"] is None:
            item["metrics"] = {
                label: {"state": "not_modeled", "reason": item["state"]}
                for label in METRICS
            }
        comparisons.append(item)
    return {
        "schema_version": "hbf-prefix-actual-pair-comparison-v1",
        "off_inventory_file_sha256": inventory_sha,
        "off_selection_review_file_sha256": selection_sha,
        "on_manifest_file_sha256": on_sha,
        "comparison_interpretation": POLICY_COMPARISON_SCOPE,
        "case_count": len(comparisons),
        "comparisons": comparisons,
    }
