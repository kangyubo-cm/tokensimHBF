"""Bind accepted H100 core assets to the unchanged full-trace off matrix."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .contracts.schema import MODEL_TP_DP, ARCHITECTURES, TRACES, expected_priority
from .matrix import audit_manifest_files, build_manifest
from .trace_plan import sha256_file

INDEX = Path("research/hbf_campaign/profiles/h100_core_pair_bindings_v1.json")
CAPACITY_REVIEW = Path(
    "research/campaigns/hbf_arch_v1/reviews/H100_M7_A0_CAPACITY_INDEPENDENT_REVIEW.json"
)
FABRIC_RUNTIME = Path("tokensim-hbf/data/topologies/common_fabric_v1.yaml")
OBS_SHA = "e59636e7c285f36e0212f9f17b7a3bab347c08cd224f85157716d94101a34b34"


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _bound(root: Path, name: str, expected: str) -> str:
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root.resolve(strict=True)):
        raise ValueError(f"asset escaped code release: {path}")
    if sha256_file(path) != expected:
        raise ValueError(f"accepted H100 asset SHA differs: {path}")
    return str(path)


def build_bindings(*, code_root: Path, observability_file: Path,
                   expected_index_sha: str) -> dict[str, Any]:
    root = code_root.resolve(strict=True)
    index_file = root / INDEX
    if sha256_file(index_file) != expected_index_sha:
        raise ValueError("H100 binding index differs from manager-accepted bytes")
    index = _read(index_file)
    if (index.get("schema_version") != "hbf-h100-core-pair-bindings-v1"
            or index.get("platform") != "H100"
            or index.get("fixed_node_qps") != 4
            or set(index.get("models") or ()) != set(MODEL_TP_DP)
            or set(index.get("architectures") or ()) != ARCHITECTURES
            or set(index.get("pairs") or ()) != {
                f"{mid}:{aid}" for mid in MODEL_TP_DP for aid in ARCHITECTURES
            }):
        raise ValueError("H100 binding index matrix/controls differ")
    obs_file = Path(observability_file)
    if sha256_file(obs_file) != OBS_SHA:
        raise ValueError("accepted B200 off observability extraction SHA differs")
    obs = _read(obs_file)
    if (obs.get("schema_version") != "hbf-observability-control-extract-v1"
            or set(obs.get("pairs") or ()) != set(index["pairs"])
            or any(value.get("status") != "frozen" for value in obs["pairs"].values())):
        raise ValueError("off observability extraction is incomplete")
    _bound(root, index["model_roster_file"], index["model_roster_sha256"])
    catalog = _bound(root, index["architecture_catalog_file"],
                     index["architecture_catalog_sha256"])
    _bound(root, index["fabric_profile_file"], index["fabric_profile_sha256"])
    _bound(root, index["audit_file"], index["audit_sha256"])
    models = index["models"]
    architectures = index["architectures"]
    pairs = index["pairs"]
    model_profiles = {
        mid: _bound(root, value["model_profile_file"], value["model_profile_sha256"])
        for mid, value in models.items()
    }
    model_psla = {
        mid: _bound(root, value["psla_file"], value["psla_sha256"])
        for mid, value in models.items()
    }
    architecture_profiles = {
        aid: _bound(root, value["device_file"], value["device_sha256"])
        for aid, value in architectures.items()
    }
    memory_profiles = {
        aid: _bound(root, value["prefix_off_memory_profile_file"],
                    value["prefix_off_memory_profile_sha256"])
        for aid, value in architectures.items()
    }
    cluster_profiles = {
        key: _bound(root, value["cluster_file"], value["cluster_sha256"])
        for key, value in pairs.items()
    }
    ledgers = {
        key: _bound(root, value["prefix_off_ledger_file"],
                    value["prefix_off_ledger_sha256"])
        for key, value in pairs.items()
    }
    review_file = root / CAPACITY_REVIEW
    if not review_file.is_file():
        raise ValueError("accepted H100 M7 A0 capacity review absent")
    review = _read(review_file)
    if (review.get("status") != "capacity_bound_confirmed_not_full_runtime_case_result"
            or review.get("trace_plan_sha256_reused") !=
            "7dd1811fec5a0f8672ff7eb1a91e8ec92dc675fd2d79e9f520182a9e6cd310a3"):
        raise ValueError("H100 M7 A0 capacity review identity differs")
    capacity_case = "h100-off-p3-m7-a0-tracea-q4"
    return {
        "architecture_catalog_file": catalog,
        "model_profiles": model_profiles,
        "model_psla": model_psla,
        "architecture_profiles": architecture_profiles,
        "memory_system_profiles": memory_profiles,
        "cluster_profiles": cluster_profiles,
        "residency_ledgers": ledgers,
        "fabric_profiles": {"common_fabric_v1": str((root / FABRIC_RUNTIME).resolve(strict=True))},
        "model_revisions": {mid: value["revision"] for mid, value in models.items()},
        "observability_requirements": obs["pairs"],
        "capability": {key: "supported" for key in pairs},
        "formal_candidates": [
            f"h100-off-p{expected_priority(mid, aid)}-{mid.lower()}-{aid.lower()}-{tid.lower()}-q4"
            for mid in MODEL_TP_DP for aid in ARCHITECTURES for tid in TRACES
        ],
        "capacity_review_files": {
            capacity_case: {"content_file": str(review_file),
                            "published_file": str(review_file)}
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--plans-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--observability-file", type=Path, required=True)
    parser.add_argument("--expected-index-sha", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit-out", type=Path, required=True)
    args = parser.parse_args()
    bindings = build_bindings(
        code_root=args.code_root, observability_file=args.observability_file,
        expected_index_sha=args.expected_index_sha,
    )
    manifest = build_manifest(
        platform="H100", plans_dir=args.plans_dir, code_root=args.code_root,
        source_dir=args.source_dir, bindings=bindings,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    audit = audit_manifest_files(manifest, compare_source_rows=False)
    audit["manifest_file_sha256"] = sha256_file(args.out)
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({
        "manifest": str(args.out), "manifest_sha256": audit["manifest_file_sha256"],
        "case_count": len(manifest["cases"]), "formal_ready_count": audit["formal_ready_count"],
        "audit_errors": audit["errors"],
    }))


if __name__ == "__main__":
    main()
