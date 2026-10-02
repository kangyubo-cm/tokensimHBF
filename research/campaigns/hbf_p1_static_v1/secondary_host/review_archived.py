"""Independently review each hash-verified final56 archive once."""
import argparse
import collections
import datetime
import hashlib
import json
import os
import pathlib
import time

ROOT = pathlib.Path("/home/kyb/HBFidea/session2/results/final56_archive_v1")
TRACES = {"thinking", "traceA", "traceB", "coder"}
MODELS = {"M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"}
PLAN_HASH_CACHE = {}

def read(path):
    return json.loads(pathlib.Path(path).read_text())

def sha(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def known_reviews():
    ids = set()
    for path in (ROOT / "reviews").glob("*.json"):
        try:
            data = read(path)
            for row in data.get("cases", []):
                if row.get("independent_review", row.get("review")) == "passed":
                    ids.add(row["case_id"])
        except (OSError, ValueError, KeyError):
            continue
    return ids

def review_one(receipt):
    cid = receipt["case_id"]
    source = receipt.get("source")
    result = (ROOT / "primary" / source / cid) if source else (ROOT / "secondary" / cid)
    case = read(result / "case.json")
    summary = read(result / "summary.json")
    status = read(result / "status.json")
    assert case["case_id"] == cid and summary["state"] == status["state"] == "succeeded"
    assert case["model"]["id"] in MODELS
    assert case["architecture"]["id"] in {"A1", "A3"} and case["trace"]["id"] in TRACES
    assert case["serving"]["target_qps_node"] == 4 and not case["serving"]["prefix_cache"]
    assert case["code"]["commit"] == receipt["code_commit"]
    plan = ROOT / "inputs" / (case["trace"]["id"] + "_q4_root_v1.jsonl")
    key = str(plan)
    if key not in PLAN_HASH_CACHE:
        PLAN_HASH_CACHE[key] = sha(plan)
    assert PLAN_HASH_CACHE[key] == case["trace"]["plan_sha256"]
    counts = collections.Counter()
    ids = set()
    with (result / "requests.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            assert row["id"] not in ids and row["status"] == "succeeded"
            assert row["produced_output_tokens"] == row["requested_output_tokens"]
            ids.add(row["id"])
            counts["requests"] += 1
            counts["input_tokens"] += row["requested_input_tokens"]
            counts["output_tokens"] += row["produced_output_tokens"]
    assert counts["requests"] == case["trace"]["request_count"] == summary["requests"]
    for key in ("input_tokens", "output_tokens"):
        assert counts[key] == case["trace"][key] == summary[key]
    assert len(summary["workers"]) == 8
    assert {worker["rank"] for worker in summary["workers"]} == set(range(8))
    assert summary["worker_threads"] == 1
    assert summary["gc"]["latency"] is None and not summary["related_work_modules_loaded"]
    backing = "ssd" if case["architecture"]["id"] == "A1" else "hbf"
    assert summary["workers"][0]["cache_config"]["weight_tier"] == backing
    if summary.get("storage") is not None:
        assert summary["storage"]["backing"] == backing
    if case["model"]["id"] == "M4":
        assert summary["node_counter_sum"].get("logical_kv_read_bytes", 0) == 0
        assert summary["node_counter_sum"].get("logical_kv_write_bytes", 0) == 0
    windows = {}
    for name in ("dynamic_batch_windows", "operator_windows", "memory_link_windows", "counter_windows"):
        file = result / (name + ".jsonl")
        assert file.is_file() and file.stat().st_size > 0
        with file.open() as stream:
            assert isinstance(json.loads(stream.readline()), dict)
        windows[name] = file.stat().st_size
    return {
        "case_id": cid, "model": case["model"]["id"],
        "architecture": case["architecture"]["id"], "trace": case["trace"]["id"],
        "code_commit": case["code"]["commit"], "counts": dict(counts),
        "window_bytes": windows, "source": source or "second_host",
        "archived_utc": receipt["archived_utc"], "independent_review": "passed",
        "reviewed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

def run_once():
    already = known_reviews()
    for path in sorted((ROOT / "receipts").glob("*.json")):
        receipt = read(path)
        cid = receipt["case_id"]
        if cid in already:
            continue
        dest = ROOT / "reviews" / ("case_" + cid + ".json")
        if dest.exists() or (ROOT / "reviews" / ("failed_" + cid + ".json")).exists():
            continue
        try:
            report = review_one(receipt)
        except Exception as exc:
            failure = ROOT / "reviews" / ("failed_" + cid + ".json")
            temp = failure.with_suffix(".tmp")
            temp.write_text(json.dumps({"case_id": cid, "error": repr(exc),
                                         "utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}, indent=2) + "\n")
            os.replace(temp, failure)
            print(cid, "REVIEW_FAILED", repr(exc), flush=True)
            continue
        temp = dest.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2) + "\n")
        os.replace(temp, dest)
        print(cid, "REVIEW_PASS", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", action="store_true")
    args = ap.parse_args()
    if not args.loop:
        run_once()
        return
    while True:
        run_once()
        time.sleep(300)

if __name__ == "__main__":
    main()
