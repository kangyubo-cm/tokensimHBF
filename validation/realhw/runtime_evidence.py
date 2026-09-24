"""Record and verify the serving runtime's measured KV-pool capacity."""
import argparse
import json
from pathlib import Path
import re


def capacity_from_log(path: Path, block_size: int | None = None) -> dict:
    text = path.read_text(errors="replace")
    matches = re.findall(r"GPU KV cache size: ([\d,]+) tokens", text)
    values = {int(value.replace(",", "")) for value in matches}
    if len(values) != 1:
        raise ValueError("log must identify one unambiguous KV token capacity")
    if block_size is None:
        match = re.search(r"(?:['\"]block_size['\"]\s*:\s*|\bblock_size=)(\d+)", text)
        if not match:
            raise ValueError("block size must be recorded or supplied explicitly")
        block_size = int(match[1])
    tokens = values.pop()
    if block_size <= 0 or tokens % block_size:
        raise ValueError("KV token capacity is not an integer number of blocks")
    return {"kv_tokens": tokens, "kv_blocks": tokens // block_size, "block_size": block_size,
            "source": str(path),
            "source_line": next(line for line in text.splitlines() if "GPU KV cache size:" in line)}


def capacity_alignment(expected: dict, result: dict) -> dict:
    actual = {name: {"kv_blocks": device["rank0_memory"]["num_gpu_blocks"],
                     "block_size": device["rank0_memory"]["block_size"]}
              for name, device in result.get("hardware_devices", {}).items()
              if "rank0_memory" in device}
    passed = bool(actual) and all(
        row["kv_blocks"] == expected["kv_blocks"] and row["block_size"] == expected["block_size"]
        for row in actual.values()
    )
    return {"passed": passed, "expected": expected, "actual": actual,
            "scope": "KV pool blocks and block size, not all runtime configuration"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server-log", required=True, type=Path)
    ap.add_argument("--block-size", type=int)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.write_text(json.dumps(capacity_from_log(args.server_log, args.block_size), indent=2) + "\n")


if __name__ == "__main__":
    main()
