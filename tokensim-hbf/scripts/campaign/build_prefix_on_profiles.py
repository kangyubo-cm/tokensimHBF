"""Versioned finite state-snapshot quotas for the paired prefix-on campaign."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / "data/memory_systems/hbf_arch_v1"
PROFILES = {
    "a0_b200_hbm_resident_v1.json": 16 * 1024 ** 3,
    "a1_b200_hbm_cm7v_ssd_v1.json": 128 * 1024 ** 3,
    "a2_b200_hbf_sram_v1.json": 128 * 1024 ** 3,
    "a3_b200_h3_hbm_hbf_v1.json": 128 * 1024 ** 3,
}


def main() -> None:
    for source, quota in PROFILES.items():
        original = json.loads((DIRECTORY / source).read_text())
        if original.get("prefix_snapshot_capacity_bytes_per_rank", 0):
            raise ValueError(f"prefix-off source profile {source} already reserves snapshots")
        candidate = dict(original)
        candidate["prefix_snapshot_capacity_bytes_per_rank"] = quota
        candidate["notes"] = (
            candidate.get("notes", "")
            + f" Prefix-on non-KV block-boundary state snapshots reserve {quota} B/rank "
              "on the model's KV backing tier (grade-D study quota); exact hits "
              "are gated by both resident KV block and finite state snapshot."
        )
        target = DIRECTORY / source.replace("_v1.json", "_prefix_on_v1.json")
        target.write_text(json.dumps(candidate, indent=2) + "\n")
        print(target.relative_to(ROOT), quota)


if __name__ == "__main__":
    main()
