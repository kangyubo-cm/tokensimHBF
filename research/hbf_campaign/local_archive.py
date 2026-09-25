"""Copy completed reviewed attempts to WSL, verify all bytes, then free server tables.

No model API is called. Remote mutations are restricted to terminal attempts
under the selected campaign and require an independently accepted result review.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path

LARGE_TABLES = ("steps.parquet", "operators.parquet", "memory_and_links.parquet", "counters.parquet")
ACCEPTED = {"accepted", "capacity_limited"}
TERMINAL = {"succeeded", "capacity_limited"}
FLOOR = 20 * 1024**3


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def key_ok(key):
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("run key must be a SHA256 identifier")


def owned_file(base, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("archive member escaped attempt")
    path = base / relative
    for parent in [path, *path.parents]:
        if parent == base:
            break
        if parent.is_symlink():
            raise ValueError("archive refuses symbolic links")
    if not path.resolve().is_relative_to(base.resolve()):
        raise ValueError("archive member escaped attempt")
    return path


def review_path(root, key):
    key_ok(key)
    return root / "autonomous" / "reviews" / (key + ".json")


def receipt_path(root, key):
    key_ok(key)
    return root / "autonomous" / "archive_receipts" / (key + ".json")


def attempt_identity(root, key):
    review = read(review_path(root, key))
    if review.get("run_key") != key or review.get("state") not in ACCEPTED:
        raise ValueError("independent result review has not accepted this case")
    if not str(review.get("reviewer", "")).startswith("automated"):
        raise ValueError("explicit automated independent review required")
    attempt = Path(review["attempt_path"])
    if not attempt.is_absolute() or attempt.is_symlink():
        raise ValueError("attempt must be an absolute real directory")
    attempt = attempt.resolve(strict=True)
    results = (root / "results").resolve(strict=True)
    if (not attempt.is_relative_to(root.resolve())
            or not attempt.is_relative_to(results) or attempt.parent.name != key):
        raise ValueError("attempt path differs from reviewed run key")
    if not re.fullmatch(r"attempt-[0-9]{4,}", attempt.name):
        raise ValueError("unexpected attempt directory")
    if attempt.parent.parent.name != review.get("case_id"):
        raise ValueError("attempt case ID mismatch")
    with sqlite3.connect("file:" + str(root / "queue/tasks.sqlite3") + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        row = db.execute("SELECT * FROM tasks_v2 WHERE run_key=?", (key,)).fetchone()
    if row is None or row["state"] not in TERMINAL or row["pid"] is not None:
        raise ValueError("worker has not exited into an accepted terminal state")
    if Path(row["output_dir"]).resolve() != attempt or row["case_id"] != review["case_id"]:
        raise ValueError("live registry attempt differs from review")
    expected = {
        "configuration_sha256": row["configuration_sha256"],
        "code_commit": row["code_commit"],
        "manifest_sha256": row["manifest_file_sha256"],
    }
    if any(review.get(field) != value for field, value in expected.items()):
        raise ValueError("review code/config/manifest identity mismatch")
    status, check = read(attempt / "status.json"), read(attempt / "session_check.json")
    if status.get("state") != row["state"] or check.get("valid") is not True:
        raise ValueError("terminal status and session check do not agree")
    if row["state"] == "capacity_limited" and review["state"] != "capacity_limited":
        raise ValueError("capacity outcome may not become performance success")
    return attempt, review


def list_ready(root):
    ready = []
    for file in sorted((root / "autonomous/reviews").glob("*.json")):
        try:
            key = file.stem
            review = read(file)
            if review.get("state") not in ACCEPTED:
                continue
            receipt = receipt_path(root, key)
            if receipt.exists() and read(receipt).get("state") == "archived_verified":
                continue
            attempt, review = attempt_identity(root, key)
            ready.append({"run_key": key, "case_id": review["case_id"], "attempt_path": str(attempt)})
        except (OSError, ValueError, KeyError, sqlite3.Error):
            continue  # No source removal is possible before full preflight.
    return {"ready": ready}


def prepare(root, key):
    attempt, review = attempt_identity(root, key)
    manifest_path = root / "autonomous/archive_manifests" / (key + ".json")
    if manifest_path.exists():
        manifest = read(manifest_path)
        if manifest["attempt_path"] != str(attempt) or manifest["run_key"] != key:
            raise ValueError("existing immutable archive manifest differs")
        return {"manifest": manifest, "manifest_sha256": digest(manifest_path)}
    files = []
    for path in sorted(attempt.rglob("*")):
        if path.is_symlink():
            raise ValueError("archive refuses symbolic links")
        if not path.is_file():
            continue
        relative = path.relative_to(attempt).as_posix()
        owned_file(attempt, relative)
        stat = path.stat()
        sha = digest(path)
        after = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("terminal output changed while being archived")
        files.append({"path": relative, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": sha})
    manifest = {
        "schema_version": "hbf-verified-archive-v1", "run_key": key,
        "case_id": review["case_id"], "attempt_path": str(attempt),
        "review_sha256": digest(review_path(root, key)), "files": files,
        "total_bytes": sum(item["bytes"] for item in files),
        "release_candidates": [item["path"] for item in files if item["path"] in LARGE_TABLES],
        "prepared_epoch_s": time.time(),
    }
    atomic(manifest_path, manifest)
    return {"manifest": manifest, "manifest_sha256": digest(manifest_path)}


def verify_copy(manifest, destination):
    destination = Path(destination)
    for item in manifest["files"]:
        path = owned_file(destination, item["path"])
        if not path.is_file() or path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
            raise ValueError("archive checksum mismatch: " + item["path"])
    return {"verified_files": len(manifest["files"]), "verified_bytes": manifest["total_bytes"]}


def release(root, key, ack):
    attempt, _ = attempt_identity(root, key)
    manifest_path = root / "autonomous/archive_manifests" / (key + ".json")
    manifest = read(manifest_path)
    sha = digest(manifest_path)
    if (ack.get("run_key") != key or ack.get("manifest_sha256") != sha
            or ack.get("verified") is not True
            or ack.get("verified_files") != len(manifest["files"])
            or ack.get("verified_bytes") != manifest["total_bytes"]
            or not str(ack.get("local_path", "")).startswith("/home/kyb/HBFidea/session2/results/")):
        raise ValueError("client did not confirm the complete exact archive")
    if digest(review_path(root, key)) != manifest["review_sha256"]:
        raise ValueError("accepted review changed after archive preparation")
    receipt_file = receipt_path(root, key)
    previous = read(receipt_file) if receipt_file.exists() else None
    if previous and (previous.get("manifest_sha256") != sha or previous.get("local_path") != ack["local_path"]):
        raise ValueError("existing archive receipt identity differs")
    by_path = {item["path"]: item for item in manifest["files"]}
    for relative in manifest["release_candidates"]:
        if relative not in LARGE_TABLES:
            raise ValueError("refusing removal outside the four completed large tables")
        path = owned_file(attempt, relative)
        if not path.exists():
            if previous is None:
                raise ValueError("source disappeared without an archive receipt")
            continue
        stat, expected = path.stat(), by_path[relative]
        if (stat.st_size, stat.st_mtime_ns) != (expected["bytes"], expected["mtime_ns"]):
            raise ValueError("frozen source changed before release")
    receipt = {
        **ack, "schema_version": "hbf-archive-receipt-v1",
        "state": "archived_verified_pending_release", "attempt_path": str(attempt),
        "review_sha256": manifest["review_sha256"], "updated_epoch_s": time.time(),
        "removed_files": [], "raw_evidence_preserved_at": ack["local_path"],
    }
    atomic(receipt_file, receipt)  # Durable proof precedes any deletion.
    removed = []
    for relative in manifest["release_candidates"]:
        path = owned_file(attempt, relative)
        if path.exists():
            path.unlink()
        removed.append(relative)
    receipt.update(state="archived_verified", removed_files=removed, updated_epoch_s=time.time())
    atomic(receipt_file, receipt)
    return receipt


def remote(config, action, key=None, payload=None):
    command = [
        "ssh", "-p", str(int(config.get("port", 13222))), "-i", config["identity_file"],
        "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
        config["host"], "python3", config["server_script"], "server",
        "--root", config["campaign_root"], "--action", action,
    ]
    if key:
        command += ["--run-key", key]
    # Configuration contains fixed absolute paths; refuse shell metacharacters
    # because ssh joins the remote argv into a shell command.
    for value in command[command.index(config["host"]) + 1:]:
        if not re.fullmatch(r"[A-Za-z0-9_./:@=-]+", value):
            raise ValueError("unsafe remote command argument")
    result = subprocess.run(command, input=json.dumps(payload) if payload else "",
                            text=True, capture_output=True, timeout=4 * 3600)
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:] or result.stdout[-2000:])
    return json.loads(result.stdout)


def usable_local_space(config, destination):
    available = shutil.disk_usage(destination).free
    drive = config.get("windows_vhd_drive")
    if drive is not None:
        if not re.fullmatch(r"[A-Z]", drive):
            raise ValueError("Windows backing drive must be one uppercase letter")
        value = subprocess.check_output([
            "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
            f"[Console]::Write((Get-PSDrive -Name {drive}).Free)",
        ], text=True, timeout=15)
        available = min(available, int(value.strip()))
    return available


def client_once(config):
    destination_root = Path(config["destination_root"]).resolve()
    required_root = Path("/home/kyb/HBFidea/session2/results").resolve()
    if not destination_root.is_relative_to(required_root):
        raise ValueError("local archive must reside under session2/results")
    destination_root.mkdir(parents=True, exist_ok=True)
    status_path = destination_root / "ARCHIVE_STATUS.json"
    ready = remote(config, "list")["ready"]
    results = []
    atomic(status_path, {"state": "running", "ready_count": len(ready), "updated_epoch_s": time.time()})
    for entry in ready:
        try:
            key = entry["run_key"]
            data = remote(config, "prepare", key)
            manifest, sha = data["manifest"], data["manifest_sha256"]
            case, attempt_name = manifest["case_id"], Path(manifest["attempt_path"]).name
            if not re.fullmatch(r"[a-z0-9-]+", case):
                raise ValueError("invalid archive case ID")
            final = destination_root / case / key / attempt_name
            incoming = destination_root / ".incoming" / case / key / attempt_name
            final.parent.mkdir(parents=True, exist_ok=True)
            if not final.exists():
                available = usable_local_space(config, destination_root)
                if available < manifest["total_bytes"] + FLOOR:
                    results.append({"run_key": key, "state": "waiting_for_local_space",
                                    "available_bytes": available,
                                    "required_bytes_with_floor": manifest["total_bytes"] + FLOOR})
                    continue
                incoming.mkdir(parents=True, exist_ok=True)
                ssh = "ssh -p %s -i %s -o BatchMode=yes -o ConnectTimeout=15" % (
                    int(config.get("port", 13222)), config["identity_file"])
                for value in [config["identity_file"], config["host"], manifest["attempt_path"]]:
                    if not re.fullmatch(r"[A-Za-z0-9_./:@=-]+", value):
                        raise ValueError("unsafe rsync path")
                command = ["rsync", "-a", "--no-owner", "--no-group", "--protect-args",
                           "--partial-dir=.rsync-partial", "--timeout=180", "-e", ssh,
                           config["host"] + ":" + manifest["attempt_path"] + "/", str(incoming) + "/"]
                result = subprocess.run(command, capture_output=True, text=True, timeout=12 * 3600)
                if result.returncode:
                    raise RuntimeError(result.stderr[-2000:] or "rsync failed")
                verified = verify_copy(manifest, incoming)
                os.replace(incoming, final)
            else:
                verified = verify_copy(manifest, final)
            ack = {"run_key": key, "manifest_sha256": sha, "verified": True,
                   "local_path": str(final), **verified}
            atomic(final.parent / "archive_manifest.json", manifest)
            atomic(final.parent / "verified_copy.json", ack)
            receipt = remote(config, "release", key, ack)
            atomic(final.parent / "server_archive_receipt.json", receipt)
            results.append({"run_key": key, "state": receipt["state"], "local_path": str(final)})
            atomic(status_path, {"state": "running", "results": results, "updated_epoch_s": time.time()})
        except Exception as exc:
            results.append({"run_key": entry["run_key"], "state": "attention_required",
                            "error": f"{type(exc).__name__}: {exc}"})
    result = {"state": "waiting_for_local_space" if any(item["state"] == "waiting_for_local_space" for item in results) else "attention_required" if any(item["state"] == "attention_required" for item in results) else "idle",
              "results": results, "ready_count": len(ready), "updated_epoch_s": time.time()}
    atomic(status_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    server = sub.add_parser("server")
    server.add_argument("--root", type=Path, required=True)
    server.add_argument("--action", choices=("list", "prepare", "release"), required=True)
    server.add_argument("--run-key")
    client = sub.add_parser("client")
    client.add_argument("--config", type=Path, required=True)
    client.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.mode == "server":
        root = args.root.resolve(strict=True)
        if not root.is_relative_to(Path("/home/kyb/HBFidea")):
            raise ValueError("server campaign must remain under /home/kyb/HBFidea")
        lock_path = root / "autonomous/archive_operation.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if args.action == "list":
                result = list_ready(root)
            elif args.action == "prepare":
                result = prepare(root, args.run_key)
            else:
                result = release(root, args.run_key, json.load(__import__("sys").stdin))
        print(json.dumps(result))
        return
    config = read(args.config)
    destination = Path(config["destination_root"])
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "archive_client.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                result = client_once(config)
            except Exception as exc:
                result = {"state": "attention_required", "error": f"{type(exc).__name__}: {exc}",
                          "updated_epoch_s": time.time()}
                atomic(destination / "ARCHIVE_STATUS.json", result)
            print(json.dumps(result), flush=True)
            if args.once:
                return
            time.sleep(max(60, int(config.get("interval_seconds", 300))))


if __name__ == "__main__":
    main()

