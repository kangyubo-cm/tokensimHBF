"""Build the H100 eight-GPU study profiles from the accepted B200 controls.

Only the compute platform, native HBM size and shared HBM/GPU entry budgets
change. HBF media, H2F, SSD, routing and common fabric remain paired controls.
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MEMORY = ROOT / "data/memory_systems/hbf_arch_v1"
CLUSTERS = ROOT / "data/clusters/hbf_arch_v1"
H100_ARRAY_BPS = 3_350_000_000_000
H100_NATIVE_HBM_BYTES = 80 * (1 << 30)
# Existing official H100 catalog runtime reserve: 392 MB NCCL + 3.5 GB framework.
H100_RUNTIME_RESERVED_BYTES = 4_169_138_176

DEVICE_FOR_ARCH = {
    "a0": "h100_hbm_control_v1",
    "a1": "h100_hbm_ssd_control_v1",
    "a2": "h100_hbf_sram_v1",
    "a3": "h100_h3_hbm_hbf_v1",
}
SOURCE_PROFILE = {
    "a0": "a0_b200_hbm_resident_v1.json",
    "a1": "a1_b200_hbm_cm7v_ssd_v1.json",
    "a2": "a2_b200_hbf_sram_v1.json",
    "a3": "a3_b200_h3_hbm_hbf_v1.json",
}


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def build_profiles() -> None:
    for arch, source_name in SOURCE_PROFILE.items():
        profile = json.loads((MEMORY / source_name).read_text())
        profile["device_id"] = DEVICE_FOR_ARCH[arch]
        if arch == "a0":
            profile["capacity_bytes"] = H100_NATIVE_HBM_BYTES
            profile["array_read_bytes_per_s"] = H100_ARRAY_BPS
            profile["array_write_bytes_per_s"] = H100_ARRAY_BPS
            profile["source_id"] = "hbf-arch-v1-h100-research"
            profile["notes"] = (
                "H100 native 80 GiB HBM study mapping; one shared 3.35e12 B/s "
                "read/write array is a grade-D paired interface budget. "
                "Official H100 compute peaks and catalog runtime reserve are retained."
            )
        elif arch == "a1":
            profile["hbm_cache_bytes_per_stack"] = H100_NATIVE_HBM_BYTES // profile["stacks"]
            profile["hbm_runtime_reserved_bytes_per_stack"] = (
                H100_RUNTIME_RESERVED_BYTES // profile["stacks"]
            )
            profile["hbm_array_read_bytes_per_s"] = H100_ARRAY_BPS
            profile["hbm_array_write_bytes_per_s"] = H100_ARRAY_BPS
            profile["primary_shared_bus_bytes_per_s"] = H100_ARRAY_BPS
            profile["notes"] += (
                " H100 variant keeps the same four CM7-V media/controller/PCIe "
                "ceilings and grade-D small-I/O curve; installed HBM is 80 GiB "
                "(20 GiB installed per stack) with a 3.35e12 B/s grade-D "
                "shared array. The existing H100 catalog runtime reserve is "
                "explicitly removed from usable near-cache capacity."
            )
        elif arch == "a2":
            profile["architecture_id"] = "A2_H100_HBF_SRAM_V1"
            profile["source_id"] = "hbf-arch-v1-h100-research"
            profile["gpu_shared_entry_bytes_per_s"] = H100_ARRAY_BPS
            profile["primary_shared_bus_bytes_per_s"] = H100_ARRAY_BPS
            profile["notes"] += (
                " H100 no-HBM variant preserves 8x512 GiB HBF, 8x40 MiB SRAM, "
                "media/H2F and phase schedule; shared GPU entry is limited to "
                "3.35e12 B/s (grade-D design)."
            )
        else:
            profile["architecture_id"] = "A3_H100_H3_V1"
            profile["source_id"] = "hbf-arch-v1-h100-research"
            profile["gpu_shared_entry_bytes_per_s"] = H100_ARRAY_BPS
            profile["primary_shared_bus_bytes_per_s"] = H100_ARRAY_BPS
            profile["hbm_array_read_bytes_per_s"] = H100_ARRAY_BPS
            profile["hbm_array_write_bytes_per_s"] = H100_ARRAY_BPS
            profile["notes"] += (
                " Hypothetical H100-compute H3 retains 8x24 GiB HBM plus "
                "8x512 GiB HBF and identical media/H2F. Shared GPU entry and "
                "HBM array each use the same 3.35e12 B/s grade-D interface "
                "budget, not two additive paths or measured H100-H3 hardware."
            )
        target = MEMORY / source_name.replace("_b200_", "_h100_")
        write_json(target, profile)


def build_clusters() -> None:
    found: set[tuple[int, int]] = set()
    for source in sorted(CLUSTERS.glob("m*_a*_b200_*.json")):
        name = source.name
        model = int(name.split("_", 1)[0][1:])
        arch = int(name.split("_", 2)[1][1:])
        if not (1 <= model <= 8 and 0 <= arch <= 3):
            continue
        found.add((model, arch))
        cluster = json.loads(source.read_text())
        for group in cluster["worker_groups"]:
            group["hardware"] = DEVICE_FOR_ARCH[f"a{arch}"]
        write_json(CLUSTERS / name.replace("_b200_", "_h100_"), cluster)
    expected = {(model, arch) for model in range(1, 9) for arch in range(4)}
    if found != expected:
        raise ValueError(f"H100 pairing requires all 32 B200 model/architecture clusters; missing={sorted(expected - found)}")


if __name__ == "__main__":
    build_profiles()
    build_clusters()
