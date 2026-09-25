"""Prefix-on campaign structure and formal per-case evidence gates.

The off schema remains unchanged. On cases are a distinct full-128 matrix
whose exact selected off identities are carried per cell.
"""
from __future__ import annotations

import copy
import re
from typing import Any

from .contracts.schema import (SCHEMA_VERSION, digest, validate_case,
                               validate_manifest)
from .prefix_actual import POLICY_COMPARISON_SCOPE
from .prefix_pair import OFF_REFERENCE_APPROVED, SNAPSHOT_MINIMUM, SNAPSHOT_SUPPORTED

PREFIX_ON_SCHEMA_VERSION = "hbf-campaign-prefix-on-v1"
PREFIX_ON_PHASE = "b200_prefix_on_v1"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")


def _off_shape(case: dict[str, Any]) -> dict[str, Any]:
    shaped = copy.deepcopy(case)
    shaped["case_id"] = (case.get("paired_off") or {}).get("case_id")
    shaped["serving"]["prefix_cache"] = False
    shaped["configuration_sha256"] = digest({
        key: value for key, value in shaped.items()
        if key != "configuration_sha256"
    })
    return shaped


def validate_prefix_on_case(case: dict[str, Any], *, formal: bool = False) -> list[str]:
    errors = []
    pair = case.get("paired_off") or {}
    if not isinstance(pair.get("case_id"), str) or "-off-" not in pair["case_id"]:
        return ["paired_off.case_id must name one prefix-off case"]
    errors += validate_case(_off_shape(case), formal=formal)
    if case.get("case_id") != pair["case_id"].replace("-off-", "-on-", 1):
        errors.append("on case ID differs from selected off case")
    if case.get("serving", {}).get("prefix_cache") is not True:
        errors.append("on serving requires prefix_cache=true")
    if case.get("configuration_sha256") != digest({
        key: value for key, value in case.items()
        if key != "configuration_sha256"
    }):
        errors.append("on configuration SHA256 differs from canonical case")
    policy = case.get("prefix_policy") or {}
    if (policy.get("comparison_interpretation") != POLICY_COMPARISON_SCOPE
            or policy.get("prefix_kv_block_tokens") != 16
            or policy.get("snapshot_boundary_tokens") != 16
            or policy.get("content_based_state_placement") is not True
            or policy.get("snapshot_write_read_cost_status") != "analytical_modeled"
            or policy.get("retention_policy") != "active_ancestor_pinned_until_release_or_preemption"
            or policy.get("eviction_policy") != "finite_quota_lru_with_pinned_references"
            or policy.get("snapshot_quota_bytes_per_rank", 0) < 0):
        errors.append("whole prefix-serving policy description incomplete")
    aid = case.get("architecture", {}).get("id")
    if aid == "A0":
        if (policy.get("internal_token_tile_policy") != "not_applicable_hbm_resident"
                or policy.get("internal_token_tile_limit_tokens") is not None):
            errors.append("A0 has no finite internal execution tile")
    elif (policy.get("internal_token_tile_policy") != "capacity_bounded_dynamic"
          or not isinstance(policy.get("internal_token_tile_limit_tokens"), int)
          or policy["internal_token_tile_limit_tokens"] < 1):
        errors.append("finite A1/A2/A3 execution tile must use actual capacity limit")
    if policy.get("snapshot_piece_page_alignment_bytes") != (0 if aid == "A0" else 4096):
        errors.append("prefix snapshot piece page geometry differs from architecture")
    restore = case.get("prefix_restore") or {}
    mid = case.get("model", {}).get("id")
    if mid not in SNAPSHOT_MINIMUM:
        errors.append("prefix snapshot model family unknown")
    elif not ({"prefix_block_mapping", "reuse_token_boundary",
               *SNAPSHOT_MINIMUM[mid]}
              <= set(restore.get("required_state_classes_provisional") or ())):
        errors.append("model-specific prefix state classes incomplete")
    for name in ("manifest_file_sha256", "configuration_sha256",
                 "plan_sha256", "source_sha256", "run_key_if_formal",
                 "approval_file_sha256", "selection_review_file_sha256"):
        if not HEX64.fullmatch(str(pair.get(name) or "")):
            errors.append(f"paired_off.{name} lacks SHA256")
    if not HEX40.fullmatch(str(pair.get("code_commit") or "")):
        errors.append("paired_off.code_commit lacks Git SHA")
    if pair.get("reference_state") != OFF_REFERENCE_APPROVED:
        errors.append("paired off version lacks manager selection")
    if not pair.get("selection_review_id") or not pair.get("approval_id"):
        errors.append("paired off selection/approval IDs absent")
    if formal:
        if (restore.get("state") != SNAPSHOT_SUPPORTED
                or restore.get("model_contract_status") != "manager_approved"
                or not restore.get("manager_review_id")
                or not HEX64.fullmatch(str(restore.get("restore_boundary_evidence_sha256") or ""))
                or not HEX64.fullmatch(str(restore.get("snapshot_cost_evidence_sha256") or ""))):
            errors.append("formal prefix restore lacks manager-approved state/cost evidence")
        if (policy.get("profile_delta_review_state") != "manager_approved"
                or not policy.get("profile_delta_review_id")
                or not HEX64.fullmatch(str(policy.get("profile_delta_review_file_sha256") or ""))):
            errors.append("formal prefix profile/ledger differences lack manager review")
        if (policy.get("non_prefix_numeric_bridge_review_state") != "manager_approved"
                or not policy.get("non_prefix_numeric_bridge_review_id")
                or not HEX64.fullmatch(str(policy.get("non_prefix_numeric_bridge_review_file_sha256") or ""))):
            errors.append("formal prefix off-to-on code bridge lacks manager review")
        if case.get("capability", {}).get("state") != "supported":
            errors.append("formal prefix model capability unsupported")
        obs = case.get("required_observability") or {}
        if (obs.get("status") != "frozen"
                or "prefix_state_snapshot" not in obs.get("required_capabilities", ())):
            errors.append("formal prefix snapshot observability not frozen")
    return errors


def validate_prefix_on_manifest(manifest: dict[str, Any], *, formal: bool = False) -> list[str]:
    errors = []
    cases = manifest.get("cases") or []
    if (manifest.get("schema_version") != PREFIX_ON_SCHEMA_VERSION
            or manifest.get("phase") != PREFIX_ON_PHASE
            or manifest.get("campaign_id") != "hbf_arch_v1"
            or manifest.get("comparison_interpretation") != POLICY_COMPARISON_SCOPE
            or manifest.get("prefix_followup", {}).get("state") != "current_on_phase"
            or manifest.get("prefix_followup", {}).get("paired_case_count") != 128
            or not HEX64.fullmatch(str(manifest.get("source_off_inventory_file_sha256") or ""))
            or not HEX64.fullmatch(str(manifest.get("off_selection_review_file_sha256") or ""))
            or len(cases) != 128):
        errors.append("prefix-on full128 manifest header/identity differs")
    off_cases = []
    on_ids = set()
    for case in cases:
        cid = case.get("case_id")
        if cid in on_ids:
            errors.append(f"repeated on case ID {cid}")
        on_ids.add(cid)
        errors += [f"{cid}: {message}" for message in
                   validate_prefix_on_case(case, formal=False)]
        if (formal and cid in (manifest.get("formal_ready_case_ids") or ())
                and validate_prefix_on_case(case, formal=True)):
            errors.append(f"{cid}: marked ready without formal prefix evidence")
        off_cases.append(_off_shape(case))
    synthetic = {
        "schema_version": SCHEMA_VERSION,
        "campaign_id": "hbf_arch_v1",
        "phase": "b200_prefix_off_v1",
        "prefix_followup": {"state": "required_pending", "paired_case_count": 128},
        "cases": off_cases,
    }
    errors += ["on matrix: " + issue for issue in validate_manifest(synthetic)]
    ready = manifest.get("formal_ready_case_ids")
    if (not isinstance(ready, list) or len(ready) != len(set(ready))
            or not set(ready) <= on_ids):
        errors.append("formal-ready on case IDs absent, repeated or outside full matrix")
    return errors
