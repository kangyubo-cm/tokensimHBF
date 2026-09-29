"""Preserve complete local M5 DP2 results as immutable verified archives."""
import datetime
import hashlib
import json
import os
import pathlib
import subprocess
import time

SOURCE = pathlib.Path("/home/kyb/HBFidea/session2/results/final56_local_m5_dp2_v1/results")
ARCHIVE = pathlib.Path("/home/kyb/HBFidea/session2/results/final56_archive_v1")

def sha(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def run_once():
    for output in sorted(SOURCE.iterdir()):
        if not output.is_dir():
            continue
        cid = output.name
        status = output / "status.json"
        summary = output / "summary.json"
        if not status.is_file() or not summary.is_file():
            continue
        if json.loads(status.read_text()).get("state") != "succeeded":
            continue
        if json.loads(summary.read_text()).get("state") != "succeeded":
            continue
        receipt = ARCHIVE / "receipts" / ("local_m5_" + cid + ".json")
        if receipt.exists():
            continue
        expected = {}
        for path in sorted(output.rglob("*")):
            if path.is_symlink():
                raise RuntimeError("unexpected local result symlink")
            if path.is_file():
                expected[str(path.relative_to(output))] = {
                    "bytes": path.stat().st_size, "sha256": sha(path)}
        assert "case.json" in expected and "summary.json" in expected
        dest = ARCHIVE / "primary" / "local_m5" / cid
        dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-a", "--partial", "--delay-updates",
                        str(output) + "/", str(dest) + "/"], check=True, timeout=3600)
        for relative, info in expected.items():
            path = dest / relative
            assert path.is_file() and path.stat().st_size == info["bytes"] and sha(path) == info["sha256"]
        case = json.loads((dest / "case.json").read_text())
        assert case["case_id"] == cid and case["model"]["id"] == "M5"
        evidence = {
            "case_id": cid, "source": "local_m5", "model": "M5",
            "architecture": case["architecture"]["id"], "trace": case["trace"]["id"],
            "code_commit": case["code"]["commit"],
            "configuration_sha256": case["configuration_sha256"],
            "remote_output": str(output),
            "archived_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "postcheck": "pending_independent_review", "files": expected,
        }
        receipt.parent.mkdir(parents=True, exist_ok=True)
        temp = receipt.with_suffix(".json.tmp")
        temp.write_text(json.dumps(evidence, indent=2) + "\n")
        os.replace(temp, receipt)
        print(cid, "LOCAL_ARCHIVE_VERIFIED", flush=True)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", action="store_true")
    args = ap.parse_args()
    if not args.loop:
        run_once()
        return
    while True:
        try:
            run_once()
        except Exception as exc:
            print("LOCAL_ARCHIVE_RETRY", repr(exc), flush=True)
        time.sleep(600)

if __name__ == "__main__":
    main()
