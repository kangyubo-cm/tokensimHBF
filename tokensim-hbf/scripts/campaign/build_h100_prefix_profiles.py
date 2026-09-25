"""Finite H100 prefix-on quotas paired to the accepted prefix-off profiles."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / "data/memory_systems/hbf_arch_v1"
PROFILES = {
    # Eight GiB is a grade-D H100 study quota: it fits the narrowest
    # stateful A0 rank (M6) while reserving finite HBM for active requests.
    "a0_h100_hbm_resident_v1.json": 8 * 1024 ** 3,
    "a1_h100_hbm_cm7v_ssd_v1.json": 128 * 1024 ** 3,
    "a2_h100_hbf_sram_v1.json": 128 * 1024 ** 3,
    "a3_h100_h3_hbm_hbf_v1.json": 128 * 1024 ** 3,
}


def build() -> list[Path]:
    targets = []
    for source_name, quota in PROFILES.items():
        source = DIRECTORY / source_name
        original = json.loads(source.read_text())
        if original.get("prefix_snapshot_capacity_bytes_per_rank", 0):
            raise ValueError(f"prefix-off H100 source already reserves snapshots: {source}")
        candidate = dict(original)
        candidate["prefix_snapshot_capacity_bytes_per_rank"] = quota
        candidate["notes"] = (
            original.get("notes", "")
            + f" Prefix-on non-KV block-boundary snapshots reserve {quota} B/rank "
              "on the declared KV backing tier (grade-D study quota), with "
              "active-lineage pins and page-aligned backing allocations. "
              "No source model storage precision or execution dtype changes."
        )
        target = DIRECTORY / source_name.replace("_v1.json", "_prefix_on_v1.json")
        target.write_text(json.dumps(candidate, indent=2, ensure_ascii=False) + "\n")
        targets.append(target)
    return targets


if __name__ == "__main__":
    for path in build():
        print(path.relative_to(ROOT))
