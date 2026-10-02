"""Relocate approved M7/M8 A1/A3 cases into the static compact host wrapper."""
import argparse, copy, hashlib, json, pathlib, re
from datetime import datetime, timezone

TRACES = ("thinking", "traceA", "traceB", "coder")
SOURCES = {
    ("M7", "A1"): "a1_32case_411dd43_cpu_8a27e150.json",
    ("M8", "A1"): "a1_32case_411dd43_cpu_8a27e150.json",
    ("M7", "A3"): "m7_16case_540f670_cpu_e716c7ce.json",
    ("M8", "A3"): "m8_a2a3_8case_corrected_049b81a_cpu_93a96732.json",
}

def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--local-plans", required=True)
    ap.add_argument("--server-root", required=True)
    ap.add_argument("--code-commit", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    repo = pathlib.Path(args.repo)
    plans = pathlib.Path(args.local_plans)
    server = pathlib.PurePosixPath(args.server_root)
    release = server / "releases" / args.code_commit
    out = pathlib.Path(args.output)
    static = json.loads(next(pathlib.Path('/home/kyb/HBFidea/manager/tmp/final56_source_cases/base').glob('*m6-a3-tracea*.json')).read_text())
    manifests = repo / "research/campaigns/hbf_arch_v1/manifests"
    origin = {name: json.loads((manifests / name).read_text()) for name in set(SOURCES.values())}
    expected = {}
    for trace in TRACES:
        path = plans / (trace + "_q4_root_v1.jsonl")
        assert path.is_file()
        rows = []
        with path.open() as stream:
            for i, line in enumerate(stream):
                if i == 128: break
                rows.append(json.loads(line))
        assert len(rows) == 128
        expected[trace] = {
            "request_count": 128,
            "input_tokens": sum(x["input_length"] for x in rows),
            "output_tokens": sum(x["output_length"] for x in rows),
        }
    cases = []
    for model in ("M7", "M8"):
        for arch in ("A1", "A3"):
            filename = SOURCES[(model, arch)]
            src = origin[filename]
            for trace in TRACES:
                matches = [x for x in src["cases"] if x["model"]["id"] == model
                           and x["architecture"]["id"] == arch and x["trace"]["id"] == trace
                           and x["case_id"].startswith("b200-off-")]
                assert len(matches) == 1, (model, arch, trace, len(matches))
                old = matches[0]
                def relocate(obj):
                    if isinstance(obj, dict):
                        return {k: relocate(v) for k, v in obj.items()}
                    if isinstance(obj, list):
                        return [relocate(v) for v in obj]
                    if not isinstance(obj, str):
                        return obj
                    m = re.match(r"^/home/kyb/HBFidea/campaigns/hbf_arch_v1/releases/[0-9a-f]{40}/", obj)
                    if m:
                        return str(release) + "/" + obj[m.end():]
                    if obj.endswith("_q4_root_v1.jsonl") or obj.endswith("_q4_root_v1.jsonl.meta.json"):
                        return str(server / "plans" / pathlib.PurePosixPath(obj).name)
                    return obj
                case = relocate(copy.deepcopy(old))
                assert case["serving"]["target_qps_node"] == 4 and not case["serving"]["prefix_cache"]
                assert case["runtime"]["latency_backend"] == "analytical"
                assert case["trace"]["plan_sha256"] == sha(plans / (trace + "_q4_root_v1.jsonl"))
                case["recording"] = copy.deepcopy(static["recording"])
                case["policy"] = copy.deepcopy(static["policy"])
                case["smoke_expected"] = expected[trace]
                case["logical_experiment_id"] = old["case_id"]
                case["replaces"] = {
                    "case_id": old["case_id"],
                    "configuration_sha256": old["configuration_sha256"],
                    "scientific_parameters": "unchanged; approved model/architecture/trace relocated to compact host wrapper",
                }
                case["source_approval"] = {
                    "manifest": filename,
                    "commit": old["code"]["commit"],
                    "configuration_sha256": old["configuration_sha256"],
                }
                case["code"] = {"root": str(release), "commit": args.code_commit, "dirty": False}
                case["tensor_residency_ledger"]["current_metadata_sha256"] = case["tensor_residency_ledger"]["sha256"]
                case["case_id"] = "static-p1-" + model.lower() + "-" + arch.lower() + "-" + trace.lower() + "-b200-off-q4-secondary-final56-v1"
                case["batch"] = 2
                for sec in ("model", "architecture", "fabric", "runtime", "tensor_residency_ledger"):
                    section = case[sec]
                    for key, value in section.items():
                        if key.endswith("_file") and isinstance(value, str) and value.startswith(str(release)):
                            skey = key[:-5] + "_sha256"
                            if skey in section:
                                local = repo / pathlib.PurePosixPath(value).relative_to(release)
                                assert local.is_file() and sha(local) == section[skey], (case["case_id"], key)
                case.pop("configuration_sha256", None)
                case["configuration_sha256"] = hashlib.sha256(json.dumps(case, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                path = out / "cases" / (case["case_id"] + ".json")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(case, ensure_ascii=False, indent=2) + "\n")
                cases.append({
                    "case_id": case["case_id"],
                    "file": str(server / "campaign" / "final56_m7m8_cases" / path.name),
                    "sha256": sha(path),
                    "batch": 2, "model": model, "architecture": arch, "trace": trace,
                    "host_slots": 1, "initial_reservation_gib": 32,
                })
    assert len(cases) == 16
    manifest = {
        "schema": "static-p1-final56-m7m8-candidate-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "repo": str(release), "root": str(server / "campaign"), "code_commit": args.code_commit,
        "scope": "M7/M8 A1/A3 complete official traces; candidate pending four model/architecture smoke checks",
        "cases": cases,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"cases": len(cases), "manifest_sha256": sha(out / "manifest.json")}))

if __name__ == "__main__":
    main()
