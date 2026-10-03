#!/usr/bin/env python3
"""Generate paired HBF / SSD configurations from any cluster file.

    python scripts/hbf/make_configs.py --cluster data/clusters/8_h100/tp8.json \
        --preset HBF1 --out tmp/hbf_h100

writes ``cluster.json`` (the input cluster with the accelerator memory replaced
through ``hardware_overrides``), ``hbf.json`` (Mooncake Store with an HBF
offload tier) and ``ssd.json`` (the same store with a capacity-matched SSD
tier). Presets reproduce the hardware points of the HBF characterization study
(arXiv:2608.11668); every value can be overridden on the command line, so the
presets are only starting points for new design points.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

GIB = 1 << 30

# (memory kind, capacity GiB, bandwidth TB/s) per accelerator and preset, and
# the shared HBF tier (capacity GiB, sequential bandwidth GB/s) of an 8-GPU node.
PAPER_PRESETS: dict[tuple[str, str], dict[str, Any]] = {
    ("h100_sxm", "HBF1"): {"memory": ("gddr7", 32, 1.792), "hbf": (24576, 1200.0)},
    ("h100_sxm", "HBF1-48GiB"): {"memory": ("gddr7", 48, 1.344), "hbf": (24576, 1200.0)},
    ("h100_sxm", "HBF2"): {"memory": ("hbm3e", 48, 1.5), "hbf": (12288, 600.0)},
    ("b200_sxm", "HBF1"): {"memory": ("gddr7", 64, 3.584), "hbf": (49152, 2400.0)},
    ("b200_sxm", "HBF1-48GiB"): {"memory": ("gddr7", 96, 2.688), "hbf": (49152, 2400.0)},
    ("b200_sxm", "HBF2"): {"memory": ("hbm3e", 96, 4.0), "hbf": (24576, 1200.0)},
}

STORE_DEFAULTS: dict[str, Any] = {
    "mode": "standalone-store",
    "protocol": "rdma",
    "global_segment_size_gb": 1,
    "local_buffer_size_gb": 1,
    # No DRAM tier in the store: every offloaded block lives on the tier under test.
    "memory_capacity_blocks": 1,
    "enable_offload": True,
    "replica_num": 1,
    "admission_policy": "always",
    "eviction_policy": "lru",
    "load_async": False,
    "transfer_overlap": False,
}


def build(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    cluster = json.loads(Path(args.cluster).read_text())
    hardware = {group["hardware"] for group in cluster["worker_groups"]}
    if len(hardware) != 1:
        raise SystemExit(f"expected one accelerator type in {args.cluster}, got {sorted(hardware)}")
    base = hardware.pop()
    preset = PAPER_PRESETS.get((base, args.preset)) if args.preset else None
    if args.preset and preset is None:
        known = sorted({p for b, p in PAPER_PRESETS if b == base})
        raise SystemExit(f"no preset {args.preset!r} for {base!r}; known: {known}")

    kind, capacity_gib, bandwidth_tbs = preset["memory"] if preset else (None, None, None)
    kind = args.memory_kind or kind
    capacity_gib = args.memory_gib or capacity_gib
    bandwidth_tbs = args.memory_tbs or bandwidth_tbs
    memory: dict[str, Any] = {}
    if kind:
        memory["kind"] = kind
    if capacity_gib:
        memory["capacity_bytes"] = int(capacity_gib * GIB)
    if bandwidth_tbs:
        memory["bandwidth_bytes_per_s"] = float(bandwidth_tbs) * 1e12
    cluster = copy.deepcopy(cluster)
    if memory:
        for group in cluster["worker_groups"]:
            overrides = dict(group.get("hardware_overrides") or {})
            overrides["memory"] = {**overrides.get("memory", {}), **memory}
            group["hardware_overrides"] = overrides

    hbf_capacity, hbf_bw = preset["hbf"] if preset else (None, None)
    hbf_capacity = args.offload_gib or hbf_capacity
    hbf_bw = args.hbf_gbps or hbf_bw
    if not hbf_capacity or not hbf_bw:
        raise SystemExit("--offload-gib and --hbf-gbps are required without a preset")
    label = f"{base}-{args.preset or 'custom'}"
    hbf = {
        "kv_connector": "MooncakeStoreConnector",
        "kv_connector_extra_config": {
            "experiment_label": f"{label}-hbf",
            **STORE_DEFAULTS,
            "offload_tier": "hbf",
            "hbf_capacity_gb": hbf_capacity,
            "hbf_seq_read_bw_gbps": hbf_bw,
            "hbf_seq_write_bw_gbps": args.hbf_write_gbps or hbf_bw,
            "hbf_read_latency_us": args.hbf_read_us,
            "hbf_write_latency_us": args.hbf_write_us,
        },
    }
    if args.offload_protocol:
        hbf["kv_connector_extra_config"]["offload_protocol"] = args.offload_protocol
    ssd = {
        "kv_connector": "MooncakeStoreConnector",
        "kv_connector_extra_config": {
            "experiment_label": f"{label}-ssd-capacity-matched",
            **STORE_DEFAULTS,
            "offload_tier": "ssd",
            "ssd_capacity_gb": hbf_capacity,
            "ssd_read_bw_gbps": args.ssd_read_gbps,
            "ssd_write_bw_gbps": args.ssd_write_gbps,
            "ssd_read_latency_us": 100,
            "ssd_write_latency_us": 200,
        },
    }
    return cluster, hbf, ssd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cluster", required=True, help="cluster JSON with one accelerator type")
    parser.add_argument("--preset", choices=sorted({p for _, p in PAPER_PRESETS}))
    parser.add_argument("--memory-kind", help="accelerator memory kind, e.g. gddr7 or hbm3e")
    parser.add_argument("--memory-gib", type=float, help="accelerator memory capacity per device (GiB)")
    parser.add_argument("--memory-tbs", type=float, help="accelerator memory bandwidth per device (TB/s)")
    parser.add_argument("--offload-gib", type=float, help="shared offload-tier capacity (GiB)")
    parser.add_argument("--hbf-gbps", type=float, help="HBF sequential read bandwidth (GB/s)")
    parser.add_argument("--hbf-write-gbps", type=float, help="HBF sequential write bandwidth (default: read)")
    parser.add_argument("--hbf-read-us", type=float, default=12.0)
    parser.add_argument("--hbf-write-us", type=float, default=120.0)
    parser.add_argument("--ssd-read-gbps", type=float, default=7.0)
    parser.add_argument("--ssd-write-gbps", type=float, default=3.0)
    parser.add_argument("--offload-protocol", help="protocol of HBF -> accelerator loads (default: store protocol)")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    cluster, hbf, ssd = build(args)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, document in (("cluster.json", cluster), ("hbf.json", hbf), ("ssd.json", ssd)):
        (args.out / name).write_text(json.dumps(document, indent=4) + "\n")
    print(f"wrote {args.out}/cluster.json, hbf.json, ssd.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
