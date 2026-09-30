"""Run one campaign case with immutable identity and streamed output."""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import math
import os
import resource
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "ARROW_NUM_THREADS"):
    os.environ[_var] = "1"

from .contracts.schema import (SCHEMA_VERSION, TERMINAL_STATUSES, task_run_key,
                               validate_case, validate_manifest)
from .capacity_outcome import classify_expected_preflight
from .trace_plan import sha256_file
from .validate_result import validate_result
from .writer import CampaignWriter


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def _verify_file(path_value: str | None, expected_sha: str | None, label: str) -> None:
    if not path_value or not expected_sha:
        raise ValueError(f"{label} file or SHA256 absent")
    if sha256_file(Path(path_value)) != expected_sha:
        raise ValueError(f"{label} SHA256 mismatch")


def _pilot_loader_time_origin(pilot: dict[str, Any], plan_file: Path,
                              expected_requests: int) -> float | None:
    """Verify an explicit pilot-only origin against the input plan before execution."""
    declared = pilot.get("loader_time_origin_s")
    if declared is None:
        return None
    if isinstance(declared, bool):
        raise ValueError("pilot loader_time_origin_s must be a finite nonnegative number")
    try:
        origin = float(declared)
    except (TypeError, ValueError) as exc:
        raise ValueError("pilot loader_time_origin_s must be numeric") from exc
    if not math.isfinite(origin) or origin < 0:
        raise ValueError("pilot loader_time_origin_s must be finite and nonnegative")
    argv = pilot["argv"]

    def option(flag: str) -> str | None:
        return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None

    if (option("--workload_type") != "qwen_jsonl"
            or option("--dataset_path") is None
            or Path(option("--dataset_path")).resolve(strict=True) != plan_file.resolve(strict=True)
            or option("--request_count") != str(expected_requests)
            or option("--dataset_skip_count") not in (None, "0")):
        raise ValueError("pilot time origin requires the exact unsliced qwen_jsonl plan")
    timestamps = []
    with plan_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line).get("timestamp")
                if isinstance(value, bool) or value is None:
                    raise ValueError("pilot time-origin plan lacks numeric timestamps")
                timestamp = float(value)
                if not math.isfinite(timestamp) or timestamp < 0:
                    raise ValueError("pilot time-origin plan has invalid timestamp")
                timestamps.append(timestamp)
    if len(timestamps) != expected_requests:
        raise ValueError("pilot time-origin plan row count differs from expected requests")
    actual = min(timestamps)
    if not math.isclose(origin, actual, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"pilot loader_time_origin_s {origin} differs from input plan minimum {actual}")
    return origin


def approval_errors(manifest: dict[str, Any], case: dict[str, Any],
                    approval: dict[str, Any], manifest_file_sha256: str) -> list[str]:
    required = {
        "schema_version": "hbf-approval-v1", "status": "approved",
        "campaign_id": manifest["campaign_id"], "phase": manifest["phase"],
        "configuration_schema_version": manifest["schema_version"],
        "manifest_file_sha256": manifest_file_sha256,
        "code_commit": case["code"]["commit"], "reviewer": "manager",
    }
    errors = [f"approval {field} mismatch" for field, expected in required.items()
              if approval.get(field) != expected]
    allowed = approval.get("allowed_case_ids")
    manifest_ids = {item["case_id"] for item in manifest["cases"]}
    if not isinstance(allowed, list) or not allowed or len(allowed) != len(set(allowed)):
        errors.append("approval allowed_case_ids must be a nonempty unique list")
    elif not set(allowed) <= manifest_ids or case["case_id"] not in allowed:
        errors.append("approval case set does not contain this valid manifest case")
    return errors


def verify_formal(*, manifest_file: Path, case_id: str, approval_file: Path,
                  campaign_root: Path, repo: Path, lease_file: Path) -> dict[str, Any]:
    approval_parent = (campaign_root / "approvals").resolve(strict=True)
    approval_path = approval_file.resolve(strict=True)
    if approval_parent not in approval_path.parents:
        raise ValueError("formal approval must reside in manager-staged approvals directory")
    manifest_file_sha256 = sha256_file(manifest_file)
    manifest = _read(manifest_file)
    from .prefix_formal import (PREFIX_ON_SCHEMA_VERSION,
                                validate_prefix_on_case,
                                validate_prefix_on_external_evidence,
                                validate_prefix_on_manifest)
    is_prefix_on = manifest.get("schema_version") == PREFIX_ON_SCHEMA_VERSION
    errors = (validate_prefix_on_manifest(manifest) if is_prefix_on
              else validate_manifest(manifest))
    if errors:
        raise ValueError("manifest structural error: " + "; ".join(errors[:10]))
    cases = [item for item in manifest["cases"] if item["case_id"] == case_id]
    if len(cases) != 1:
        raise ValueError("case id absent or repeated in manifest")
    case = cases[0]
    errors = (validate_prefix_on_case(case, formal=True) if is_prefix_on
              else validate_case(case, formal=True))
    if is_prefix_on and case_id not in manifest.get("formal_ready_case_ids", ()):
        errors.append("prefix-on case absent from frozen formal-ready set")
    if is_prefix_on and not errors:
        errors += validate_prefix_on_external_evidence(
            manifest, case, campaign_root
        )
    if errors:
        raise ValueError("case formal error: " + "; ".join(errors))
    approval = _read(approval_path)
    errors = approval_errors(manifest, case, approval, manifest_file_sha256)
    if errors:
        raise ValueError("; ".join(errors))
    if _git(repo, "rev-parse", "HEAD") != case["code"]["commit"]:
        raise ValueError("running checkout commit differs from case/approval")
    if _git(repo, "status", "--porcelain"):
        raise ValueError("formal release checkout is dirty")
    run_key = task_run_key("formal", case_id, manifest_file_sha256,
                           case["configuration_sha256"], case["code"]["commit"])
    expected_lease = (campaign_root / "leases" / f"{run_key}.json").resolve()
    if lease_file.resolve(strict=True) != expected_lease:
        raise ValueError("lease file is outside the unique dispatch queue")
    lease = _read(lease_file)
    if (lease.get("status") != "active" or lease.get("case_id") != case_id
            or lease.get("run_key") != run_key
            or lease.get("manifest_file_sha256") != manifest_file_sha256
            or lease.get("configuration_sha256") != case["configuration_sha256"]
            or lease.get("code_commit") != case["code"]["commit"]
            or lease.get("expires_epoch_s", 0) <= time.time()):
        raise ValueError("lease is absent, stale, or bound to another case")
    for label, item in (("trace plan", case["trace"]), ("source trace", case["trace"])):
        key_file, key_sha = (("plan_file", "plan_sha256") if label == "trace plan"
                             else ("source_file", "source_sha256"))
        _verify_file(item.get(key_file), item.get(key_sha), label)
    for label, item in (("model", case["model"]), ("architecture", case["architecture"]),
                        ("fabric", case["fabric"])):
        _verify_file(item.get("profile_file"), item.get("profile_sha256"), label)
        _verify_file(item.get("approved_spec_file"), item.get("approved_spec_sha256"),
                     label + " approved spec")
    for key_file, key_sha, label in (("model_psla_file", "model_psla_sha256", "model PSLA"),
                                     ("cluster_file", "cluster_sha256", "cluster"),
                                     ("memory_system_profile_file", "memory_system_profile_sha256",
                                      "memory system")):
        if label == "memory system" and case["architecture"]["id"] not in {"A0", "A1", "A2", "A3"}:
            continue
        _verify_file(case["runtime"].get(key_file), case["runtime"].get(key_sha), label)
    _verify_file(case["tensor_residency_ledger"].get("file"),
                 case["tensor_residency_ledger"].get("sha256"), "tensor ledger")
    return {"case": case, "manifest_file_sha256": manifest_file_sha256,
            "approval_id": approval.get("approval_id"),
            "approval_file_sha256": sha256_file(approval_path), "lease_id": lease.get("lease_id")}


def verify_window(*, case_file: Path, repo: Path) -> dict[str, Any]:
    """Identity of one windowed-trace case: exact files, clean release, commit."""
    case_file_sha256 = sha256_file(case_file)
    case = _read(case_file)
    if case.get("schema_version") != "hbf-window-case-v1":
        raise ValueError("window case needs schema_version hbf-window-case-v1")
    if _git(repo, "rev-parse", "HEAD") != case["code"]["commit"]:
        raise ValueError("running checkout commit differs from window case")
    if _git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("window release checkout is dirty")
    trace = case["trace"]
    _verify_file(trace.get("plan_file"), trace.get("plan_sha256"), "window trace plan")
    for key_file, key_sha, label in (("model_psla_file", "model_psla_sha256", "model PSLA"),
                                     ("cluster_file", "cluster_sha256", "cluster"),
                                     ("memory_system_profile_file", "memory_system_profile_sha256",
                                      "memory system")):
        _verify_file(case["runtime"].get(key_file), case["runtime"].get(key_sha), label)
    return {"case": case, "case_file": str(case_file), "case_file_sha256": case_file_sha256,
            "code_commit": case["code"]["commit"]}


def case_argv(case: dict[str, Any], result_dir: Path) -> list[str]:
    runtime, serving, model, trace = (case[k] for k in ("runtime", "serving", "model", "trace"))
    argv = [
        "--qps", str(serving["target_qps_node"]),
        "--batching", "paged-attn", "--block_size", str(serving["block_tokens"]),
        "--model", runtime["model_psla_file"],
        "--cluster", runtime["cluster_file"],
        "--dataset_path", trace["plan_file"], "--workload_type", "qwen_jsonl",
        "--request_count", str(trace["request_count"]),
        "--max_parallem_sum", str(serving["max_active_per_replica"]),
        "--max_num_batched_tokens", str(serving["max_step_tokens"]),
        "--effective_max_context_tokens", str(serving["max_context_tokens"]),
        "--kv_allocation_mode", serving["kv_allocation_mode"],
        "--tensor_parallel_size", str(model["tp"]),
        "--pipeline_parallel_size", str(model["pp"]),
        "--data_parallel_size", str(model["dp"]),
        "--no-enable_expert_parallel",
        "--random_seed", str(serving["seed"]),
        "--prefix_cache", "on" if serving["prefix_cache"] else "off",
        "--dp_affinity_policy", "stable_hash",
        "--verbose", "none", "--data_root", runtime["data_root"],
        "--latency_backend", runtime["latency_backend"],
        "--latency_fallback", runtime["latency_fallback"],
        "--decode_attention_grouping", runtime["decode_attention_grouping"],
        "--results_path", str(result_dir),
    ]
    if runtime.get("operator_backend") is not None:
        argv += ["--operator_backend", runtime["operator_backend"]]
    if runtime.get("memory_system_profile_file") is not None:
        argv += ["--memory_system_profile", runtime["memory_system_profile_file"]]
    return argv


def _cpu_io() -> dict[str, int | float | None]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    io: dict[str, int] = {}
    try:
        for line in Path("/proc/self/io").read_text().splitlines():
            key, value = line.split(":", 1)
            io[key] = int(value.strip())
    except OSError:
        pass
    return {"cpu_user_s": usage.ru_utime, "cpu_system_s": usage.ru_stime,
            "peak_rss_kib": usage.ru_maxrss,
            "read_bytes": io.get("read_bytes"), "write_bytes": io.get("write_bytes")}


def _output_bytes(root: Path) -> int:
    return sum(file.stat().st_size for file in root.rglob("*") if file.is_file())


def run(*, mode: str, repo: Path, output: Path, manifest_file: Path | None = None,
        case_id: str | None = None, approval_file: Path | None = None,
        campaign_root: Path | None = None, lease_file: Path | None = None,
        pilot_config: Path | None = None) -> dict[str, Any]:
    repo = repo.resolve(strict=True)
    if output.exists():
        raise FileExistsError(f"case output already exists: {output}")
    pilot_loader_time_origin_s = None
    if mode == "formal":
        if not all((manifest_file, case_id, approval_file, campaign_root, lease_file)):
            raise ValueError("formal mode requires manifest, case, approval, campaign root and lease")
        identity = verify_formal(manifest_file=manifest_file, case_id=case_id,
                                 approval_file=approval_file, campaign_root=campaign_root,
                                 repo=repo, lease_file=lease_file)
        case = identity["case"]
        expected = case["trace"]["request_count"]
        plan_file = Path(case["trace"]["plan_file"])
        argv_factory = lambda result_dir: case_argv(case, result_dir)
    elif mode == "window":
        if pilot_config is None:
            raise ValueError("window mode requires the case configuration file")
        identity = verify_window(case_file=pilot_config, repo=repo)
        case = identity["case"]
        case_id = case["case_id"]
        expected = case["trace"]["request_count"]
        plan_file = Path(case["trace"]["plan_file"])
        argv_factory = lambda result_dir: case_argv(case, result_dir)
    elif mode in {"pilot", "exploration"}:
        if pilot_config is None:
            raise ValueError("pilot mode requires pilot_config")
        pilot = _read(pilot_config)
        if mode == "pilot" and pilot.get("non_scientific") is not True:
            raise ValueError("pilot config must explicitly mark non_scientific=true")
        if mode == "exploration":
            from .exploration import validate_config
            validate_config(pilot, repo)
        expected = int(pilot["expected_requests"])
        if not (1 <= expected <= 2000):
            raise ValueError("pilot request count must be 1..2000")
        plan_file = Path(pilot["plan_file"])
        pilot_loader_time_origin_s = _pilot_loader_time_origin(pilot, plan_file, expected)
        identity = {"pilot_config_sha256": sha256_file(pilot_config),
                    "code_commit": _git(repo, "rev-parse", "HEAD")}
        if mode == "exploration":
            identity["experiment_scope"] = pilot["experiment_scope"]
            identity["source_configuration_sha256"] = pilot["source_configuration_sha256"]
        if pilot_loader_time_origin_s is not None:
            identity["pilot_loader_time_origin_s"] = pilot_loader_time_origin_s
            identity["pilot_loader_time_origin_source"] = "input_plan_min_timestamp_preflight"
        argv_factory = lambda result_dir: [*pilot["argv"], "--results_path", str(result_dir)]
    else:
        raise ValueError("mode must be formal, pilot or exploration")
    output.mkdir(parents=True)
    _atomic_json(output / "manifest.json", {"mode": mode, "identity": identity,
                                                   "case": identity.get("case") if mode in {"formal", "window"} else pilot})
    writer = CampaignWriter(
        output, expected_requests=expected,
        counter_min_interval_s=(float(identity["case"]["recording"].get("counter_min_interval_s", 0.0))
                                if mode == "window" else 0.0),
    )
    status = {"state": "running", "mode": mode, "case_id": case_id,
              "started_utc": _utc(), "identity": {k: v for k, v in identity.items() if k != "case"}}
    _atomic_json(output / "status.json", status)
    _atomic_json(output / "progress.json", {
        "events": 0, "sim_time_s": 0.0, "wall_elapsed_s": 0.0,
        "phase": "simulating",
        "arrived_requests": 0, "succeeded_requests": 0, "step_count": 0,
        "produced_output_tokens": 0,
        "updated_utc": status["started_utc"],
    })
    wall_start = time.perf_counter()
    usage_start = _cpu_io()
    terminal = "failed"
    reason: str | None = None
    result_file: Path | None = None
    last_event_s = 0.0
    last_progress_wall = wall_start
    event_count = 0
    event_type_counts: dict[str, int] = {}
    succeeded_requests = 0
    produced_output_tokens_authoritative = 0

    def progress_counts() -> dict[str, int]:
        return {
            "arrived_requests": event_type_counts.get("request_arrival", 0),
            "succeeded_requests": succeeded_requests,
            "step_count": event_type_counts.get("step", 0),
            "produced_output_tokens": produced_output_tokens_authoritative,
        }

    def sink(event: dict[str, Any]) -> None:
        nonlocal last_event_s, last_progress_wall, event_count
        nonlocal succeeded_requests, produced_output_tokens_authoritative
        writer(event)
        last_event_s = max(last_event_s, float(event["sim_time_s"]))
        event_count += 1
        kind = event["event_type"]
        event_type_counts[kind] = event_type_counts.get(kind, 0) + 1
        payload = event["payload"]
        if kind == "request_final" and payload.get("status") == "succeeded":
            succeeded_requests += 1
        elif kind == "step" and payload.get("output_count_authoritative") is True:
            # The producer marks this count authoritative; no request scan.
            produced = payload.get("produced_output_tokens")
            if isinstance(produced, int) and not isinstance(produced, bool) and produced >= 0:
                produced_output_tokens_authoritative += produced
        now = time.perf_counter()
        if now - last_progress_wall >= 30.0:
            _atomic_json(output / "progress.json", {
                "events": event_count, "sim_time_s": last_event_s,
                "phase": "simulating",
                "wall_elapsed_s": now - wall_start, "updated_utc": _utc(),
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                **progress_counts()})
            last_progress_wall = now

    def term_handler(signum, frame) -> None:
        raise TimeoutError(f"terminated by signal {signum}")

    old_handler = signal.signal(signal.SIGTERM, term_handler)
    original_cwd = Path.cwd()
    try:
        with (output / "run.log").open("w", encoding="utf-8") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                try:
                    benchmark_root = repo / "tokensim-hbf"
                    sys.path.insert(0, str(benchmark_root))
                    os.chdir(benchmark_root)
                    import benchmark
                    argv = argv_factory(output / "engine")
                    args = benchmark.build_parser().parse_args(argv)
                    if args.trace_timestamp_scale is not None or args.trace_target_qps is not None:
                        raise ValueError("prepared trace would be scaled a second time")
                    benchmark.main(args, campaign_event_sink=sink)
                    result_file = output / "engine" / f"result_{args.qps}.json"
                    if not result_file.is_file():
                        raise RuntimeError("benchmark returned without a result file")
                    terminal = "succeeded"
                except TimeoutError as exc:
                    terminal, reason = "incomplete_timeout", str(exc)
                    traceback.print_exc()
                except Exception as exc:
                    capacity_receipt = classify_expected_preflight(
                        case=identity.get("case"), plan_file=plan_file,
                        exception=exc, event_count=event_count,
                        event_type_counts=event_type_counts, result_file=result_file,
                    )
                    if capacity_receipt is not None:
                        terminal = "capacity_limited"
                        _atomic_json(output / "capacity_preflight.json", capacity_receipt)
                    else:
                        proposed = getattr(exc, "campaign_status", None)
                        terminal = proposed if proposed in TERMINAL_STATUSES else "failed"
                    reason = f"{type(exc).__name__}: {exc}"
                    traceback.print_exc()
    finally:
        os.chdir(original_cwd)
        signal.signal(signal.SIGTERM, old_handler)
        event_counts: dict[str, Any] | None = None
        session_check: dict[str, Any] | None = None
        try:
            finalization_progress = {
                "events": event_count, "sim_time_s": last_event_s,
                "wall_elapsed_s": time.perf_counter() - wall_start,
                "updated_utc": _utc(), "phase": "finalizing",
                "engine_terminal": terminal,
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                **progress_counts(),
            }
            _atomic_json(output / "progress.json", finalization_progress)
            event_counts = writer.close(terminal_status=terminal, reason=reason,
                                        sim_time_s=last_event_s, plan_file=plan_file)
            _atomic_json(output / "progress.json", {
                **finalization_progress, "phase": "validating",
                "wall_elapsed_s": time.perf_counter() - wall_start,
                "updated_utc": _utc(),
            })
            session_check = validate_result(output_dir=output, plan_file=plan_file,
                                            expected_requests=expected, terminal_status=terminal,
                                            case=identity.get("case"),
                                            pilot_loader_time_origin_s=pilot_loader_time_origin_s)
            _atomic_json(output / "session_check.json", session_check)
            if not session_check["valid"]:
                terminal = "failed"
                reason = f"session_check_failed: {session_check['error_count']} issue(s)"
        except Exception as exc:
            terminal = "failed"
            reason = f"output_finalization_failed: {type(exc).__name__}: {exc}"
            with (output / "run.log").open("a", encoding="utf-8") as log:
                traceback.print_exc(file=log)
        usage_end = _cpu_io()
        runtime = {"wall_time_s": time.perf_counter() - wall_start,
                   "started_utc": status["started_utc"], "finished_utc": _utc(),
                   "usage_start": usage_start, "usage_end": usage_end,
                   "cpu_user_s": usage_end["cpu_user_s"] - usage_start["cpu_user_s"],
                   "cpu_system_s": usage_end["cpu_system_s"] - usage_start["cpu_system_s"],
                   "peak_rss_kib": usage_end["peak_rss_kib"],
                   "read_bytes": (usage_end["read_bytes"] - usage_start["read_bytes"]
                                  if usage_end["read_bytes"] is not None and usage_start["read_bytes"] is not None else None),
                   "write_bytes": (usage_end["write_bytes"] - usage_start["write_bytes"]
                                   if usage_end["write_bytes"] is not None and usage_start["write_bytes"] is not None else None),
                   "event_counts": event_counts,
                   "engine_result_file": str(result_file) if result_file else None,
                   "session_check_valid": session_check["valid"] if session_check else False}
        _atomic_json(output / "progress.json", {
            "events": event_count, "sim_time_s": last_event_s,
            "wall_elapsed_s": runtime["wall_time_s"],
            "updated_utc": runtime["finished_utc"],
            "peak_rss_kib": runtime["peak_rss_kib"], "terminal": terminal,
            "phase": "terminal",
            **progress_counts()})
        _atomic_json(output / "runtime.json", runtime)
        status.update({"state": terminal, "reason": reason,
                       "finished_utc": runtime["finished_utc"],
                       "engine_result_file": runtime["engine_result_file"],
                       "session_check_valid": runtime["session_check_valid"],
                       "manager_review": "pending"})
        _atomic_json(output / "status.json", status)
        runtime["output_bytes"] = _output_bytes(output)
        _atomic_json(output / "runtime.json", runtime)
        if result_file and result_file.exists():
            _atomic_json(output / "summary.json", {
                "case_id": case_id, "mode": mode, "engine_result": _read(result_file),
                "event_counts": event_counts, "session_check": session_check,
                "terminal_status": terminal, "manager_review": "pending"})
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("formal", "pilot", "exploration", "window"), required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--case-id")
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--campaign-root", type=Path)
    parser.add_argument("--lease", type=Path)
    parser.add_argument("--pilot-config", type=Path,
                        help="pilot/exploration configuration, or the window case file")
    args = parser.parse_args()
    status = run(mode=args.mode, repo=args.repo, output=args.output,
                 manifest_file=args.manifest, case_id=args.case_id,
                 approval_file=args.approval, campaign_root=args.campaign_root,
                 lease_file=args.lease, pilot_config=args.pilot_config)
    print(json.dumps({"state": status["state"], "reason": status.get("reason"),
                      "output": str(args.output)}))
    raise SystemExit(0 if status["state"] == "succeeded" else 2)


if __name__ == "__main__":
    main()
