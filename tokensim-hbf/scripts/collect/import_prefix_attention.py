#!/usr/bin/env python3
"""Add measured rectangular attention to an explicitly selected operator package."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from TokenSim.operator_data.package import OperatorDataPackage, SourceRecord


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--measurements", type=Path, required=True)
    args = ap.parse_args()
    data = json.loads(args.measurements.read_text())
    if data["failures"]:
        ap.error("measurement failures must be resolved before import")
    package = OperatorDataPackage.load(args.package)
    source = f"measured:{package.device_id}:prefix-attention"
    sources = dict(package.meta.sources)
    sources[source] = SourceRecord(source_id=source, grade="A", method="measured",
        reference=str(args.measurements), notes=f"{data['protocol']}; {data['environment']}",
        device=package.device_id, backend=package.backend)
    tables = dict(package.tables)
    tables["prefix_attention"] = [{**data["geometry"], **r, "source_id": source} for r in data["measurements"]]
    meta = replace(package.meta, sources=sources, dataset_version=package.dataset_version + "+rectangular-attention")
    OperatorDataPackage.from_rows(meta, tables, analysis=package.analysis).write(args.package)
    print("imported", len(tables["prefix_attention"]), "rectangular attention points")


if __name__ == "__main__":
    main()
