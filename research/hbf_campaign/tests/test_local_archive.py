import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research.hbf_campaign.local_archive import (
    LARGE_TABLES, atomic, list_ready, prepare, release, verify_copy, usable_local_space,
)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "campaign"
        self.key = "a" * 64
        self.cid = "h100-off-p1-m4-a3-traceb-q4"
        self.attempt = self.root / "results" / self.cid / self.key / "attempt-0001"
        self.attempt.mkdir(parents=True)
        (self.root / "queue").mkdir()
        with sqlite3.connect(self.root / "queue/tasks.sqlite3") as db:
            db.execute("""CREATE TABLE tasks_v2
                (run_key TEXT,state TEXT,pid INTEGER,output_dir TEXT,case_id TEXT,
                 configuration_sha256 TEXT,code_commit TEXT,manifest_file_sha256 TEXT)""")
            db.execute("INSERT INTO tasks_v2 VALUES (?,?,?,?,?,?,?,?)", (
                self.key, "succeeded", None, str(self.attempt), self.cid,
                "b" * 64, "c" * 40, "d" * 64))
        atomic(self.attempt / "status.json", {"state": "succeeded"})
        atomic(self.attempt / "session_check.json", {"valid": True})
        atomic(self.attempt / "engine/result_4.0.json", {"duration": 1.0})
        (self.attempt / "requests.parquet").write_bytes(b"request evidence")
        for i, name in enumerate(LARGE_TABLES):
            (self.attempt / name).write_bytes(bytes([i]) * (1024 + i))
        atomic(self.root / "autonomous/reviews" / (self.key + ".json"), {
            "run_key": self.key, "case_id": self.cid, "state": "accepted",
            "reviewer": "automated_independent_review_v1", "attempt_path": str(self.attempt),
            "configuration_sha256": "b" * 64, "code_commit": "c" * 40,
            "manifest_sha256": "d" * 64,
        })

    def tearDown(self):
        self.temp.cleanup()

    def copy_and_ack(self):
        prepared = prepare(self.root, self.key)
        local = Path(self.temp.name) / "copied"
        shutil.copytree(self.attempt, local)
        verified = verify_copy(prepared["manifest"], local)
        ack = {"run_key": self.key, "manifest_sha256": prepared["manifest_sha256"],
               "verified": True, "local_path": "/home/kyb/HBFidea/session2/results/fixture",
               **verified}
        return prepared, local, ack

    def test_complete_copy_required_then_only_large_tables_are_removed_idempotently(self):
        self.assertEqual(len(list_ready(self.root)["ready"]), 1)
        prepared, local, ack = self.copy_and_ack()
        bad = {**ack, "manifest_sha256": "f" * 64}
        with self.assertRaises(ValueError):
            release(self.root, self.key, bad)
        self.assertTrue(all((self.attempt / name).exists() for name in LARGE_TABLES))
        receipt = release(self.root, self.key, ack)
        self.assertEqual(receipt["state"], "archived_verified")
        self.assertTrue(all(not (self.attempt / name).exists() for name in LARGE_TABLES))
        self.assertEqual((self.attempt / "requests.parquet").read_bytes(), b"request evidence")
        self.assertEqual(verify_copy(prepared["manifest"], local)["verified_files"],
                         len(prepared["manifest"]["files"]))
        self.assertEqual(list_ready(self.root)["ready"], [])
        self.assertEqual(release(self.root, self.key, ack)["state"], "archived_verified")

    def test_corrupt_copy_running_worker_and_changed_source_never_release(self):
        prepared, local, ack = self.copy_and_ack()
        (local / "steps.parquet").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            verify_copy(prepared["manifest"], local)
        (self.attempt / "steps.parquet").write_bytes(b"unexpected mutation")
        with self.assertRaisesRegex(ValueError, "source changed"):
            release(self.root, self.key, ack)
        self.assertTrue((self.attempt / "counters.parquet").exists())
        with sqlite3.connect(self.root / "queue/tasks.sqlite3") as db:
            db.execute("UPDATE tasks_v2 SET state='running',pid=123")
        with self.assertRaisesRegex(ValueError, "has not exited"):
            prepare(self.root, self.key)

    def test_crash_during_release_keeps_verified_local_copy_and_can_resume(self):
        prepared, local, ack = self.copy_and_ack()
        original = Path.unlink
        def interrupted(path, *args, **kwargs):
            if path == self.attempt / "operators.parquet":
                raise OSError("fixture interruption")
            return original(path, *args, **kwargs)
        with patch.object(Path, "unlink", interrupted):
            with self.assertRaises(OSError):
                release(self.root, self.key, ack)
        receipt = json.loads((self.root / "autonomous/archive_receipts" / (self.key + ".json")).read_text())
        self.assertEqual(receipt["state"], "archived_verified_pending_release")
        self.assertEqual(len(list_ready(self.root)["ready"]), 1)
        verify_copy(prepared["manifest"], local)
        self.assertEqual(release(self.root, self.key, ack)["state"], "archived_verified")

    def test_virtual_wsl_free_space_does_not_hide_smaller_windows_backing_drive(self):
        from types import SimpleNamespace
        with (patch("research.hbf_campaign.local_archive.shutil.disk_usage",
                    return_value=SimpleNamespace(free=533_000_000_000)),
              patch("research.hbf_campaign.local_archive.subprocess.check_output",
                    return_value="75000000000") as probe):
            self.assertEqual(usable_local_space({"windows_vhd_drive": "D"}, self.root),
                             75_000_000_000)
            self.assertIn("Get-PSDrive -Name D", probe.call_args.args[0][-1])
            with self.assertRaises(ValueError):
                usable_local_space({"windows_vhd_drive": "D;invalid"}, self.root)

    def test_symlink_and_wrong_review_identity_are_rejected_before_copy(self):
        (self.attempt / "outside").symlink_to(Path(self.temp.name))
        with self.assertRaisesRegex(ValueError, "symbolic"):
            prepare(self.root, self.key)
        (self.attempt / "outside").unlink()
        review = self.root / "autonomous/reviews" / (self.key + ".json")
        row = json.loads(review.read_text())
        row["code_commit"] = "e" * 40
        atomic(review, row)
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            prepare(self.root, self.key)


if __name__ == "__main__":
    unittest.main()

