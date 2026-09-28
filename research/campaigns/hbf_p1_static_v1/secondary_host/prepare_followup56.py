"""Prepare M4-M6 A1/A3 follow-up on the second host without science edits."""
import argparse, copy, hashlib, json, pathlib, re
from datetime import datetime, timezone

def digest(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--server-root", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    source = pathlib.Path(args.source)
    repo = pathlib.Path(args.repo)
    out = pathlib.Path(args.output)
    server_root = pathlib.PurePosixPath(args.server_root)
    case_dir = server_root / "campaign" / "final56_followup_cases"
    pattern = re.compile(r"^/home/kyb/HBFidea/campaigns/hbf_p1_static_v1/releases/[0-9a-f]{40}/")
    selected = []
    for path in sorted(source.rglob("*.json")):
        original = json.loads(path.read_text())
        model = original["model"]["id"]
        arch = original["architecture"]["id"]
        trace = original["trace"]["id"]
        if model not in {"M4", "M5", "M6"} or arch not in {"A1", "A3"}:
            continue
        if model == "M4" and trace == "coder":
            continue
        def relocate(value):
            if isinstance(value, dict):
                return {key: relocate(item) for key, item in value.items()}
            if isinstance(value, list):
                return [relocate(item) for item in value]
            if not isinstance(value, str):
                return value
            if pattern.match(value):
                return pattern.sub(str(server_root / "code") + "/", value)
            if value.endswith("_q4_root_v1.jsonl") or value.endswith("_q4_root_v1.jsonl.meta.json"):
                return str(server_root / "plans" / pathlib.PurePosixPath(value).name)
            return value
        case = relocate(copy.deepcopy(original))
        old_id = original["case_id"]
        case["case_id"] = old_id + "-secondary-final56-v1"
        case["logical_experiment_id"] = original.get("logical_experiment_id", old_id)
        case["replaces"] = {
            "case_id": old_id,
            "configuration_sha256": original["configuration_sha256"],
            "scientific_parameters": "unchanged; host/code relocation only",
        }
        case["code"] = {"root": str(server_root / "code"), "commit": "eb6b2f09a6298a9c7b23da559249ca4c3da071b3", "dirty": False}
        case.pop("configuration_sha256", None)
        case["configuration_sha256"] = hashlib.sha256(canonical(case)).hexdigest()
        for section in [case["model"], case["architecture"], case["fabric"], case["runtime"], case["tensor_residency_ledger"]]:
            for key, value in section.items():
                if key.endswith("_file") and isinstance(value, str) and value.startswith(str(server_root / "code")):
                    sha_key = key[:-5] + "_sha256"
                    if sha_key in section:
                        local = repo / pathlib.PurePosixPath(value).relative_to(server_root / "code")
                        assert local.is_file() and digest(local) == section[sha_key], (case["case_id"], key)
        rel = "cases/" + case["case_id"] + ".json"
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(case, ensure_ascii=False, indent=2) + "\n"
        target.write_text(payload)
        selected.append({
            "case_id": case["case_id"],
            "file": str(case_dir / (case["case_id"] + ".json")),
            "sha256": digest(target),
            "batch": case["batch"],
            "model": model,
            "architecture": arch,
            "trace": trace,
            "host_slots": 1,
            "initial_reservation_gib": 6 if model == "M4" else 8 if model == "M5" else 32,
        })
    assert len(selected) == 22, len(selected)
    priority = {"M4": 0, "M5": 1, "M6": 2}
    trace_priority = {"thinking": 0, "traceA": 1, "traceB": 2, "coder": 3}
    selected.sort(key=lambda row: (priority[row["model"]], trace_priority[row["trace"]], row["architecture"]))
    manifest = {
        "schema": "static-p1-final56-followup-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "repo": str(server_root / "code"),
        "root": str(server_root / "campaign"),
        "code_commit": "eb6b2f09a6298a9c7b23da559249ca4c3da071b3",
        "scope": "M4-M6 A1/A3 full official traces except M4 coder already executing on node04",
        "cases": selected,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"count": len(selected), "by_model": {m: sum(x["model"] == m for x in selected) for m in priority}, "manifest_sha256": digest(out / "manifest.json")}))

if __name__ == "__main__":
    main()
