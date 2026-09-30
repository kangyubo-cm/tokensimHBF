"""Guarded retirement never changes a started attempt."""
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research.hbf_campaign import pending_migration as migration


class PendingMigrationTests(unittest.TestCase):
    def _fixture(self, root: Path, *, started: bool):
        (root / "queue").mkdir()
        (root / "reports").mkdir()
        registry = root / "queue/batches.json"
        hold = root / "queue/admission_holds.json"
        registry.write_text(json.dumps({"schema_version": "hbf-batch-registry-v1",
                                        "batches": []}))
        hold.write_text(json.dumps({"schema_version": "hbf-admission-holds-v1",
                                    "hold_run_keys": ["a" * 64]}))
        db = sqlite3.connect(root / "queue/tasks.sqlite3")
        db.execute("""CREATE TABLE tasks_v2 (
            run_key TEXT PRIMARY KEY,case_id TEXT,state TEXT,attempt INTEGER,
            pid INTEGER,pid_start_ticks INTEGER,uid INTEGER,output_dir TEXT,
            reason TEXT
        )""")
        db.execute("INSERT INTO tasks_v2 VALUES (?,?,?,?,?,?,?,?,?)",
                   ("a" * 64, "fixture", "running" if started else "pending",
                    1 if started else 0, 123 if started else None,
                    456 if started else None, 1000 if started else None,
                    "/frozen/attempt" if started else None, None))
        db.commit()
        db.close()
        op = migration.Migration.__new__(migration.Migration)
        op.plan = {
            "operation_id": "fixture", "stage": "off",
            "old_pending": [{"run_key": "a" * 64, "case_id": "fixture"}],
        }
        op.receipts = root / "reports/migration_fixture"
        op.registry = registry
        op.hold = hold
        op._started_unchanged = lambda: 0
        op._receipt("append", {"registry_sha256_after":
                              hashlib.sha256(registry.read_bytes()).hexdigest()})
        op._receipt("hold", {"hold_sha256":
                            hashlib.sha256(hold.read_bytes()).hexdigest()})
        return op

    def test_exact_new_start_pause_is_required_before_migration(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "queue").mkdir()
            status = root / "queue/dispatcher_status.json"
            status.write_text(json.dumps({
                "pid": 123, "admission_control_state": "open",
                "admission_control_sha256": None,
            }))
            op = migration.Migration.__new__(migration.Migration)
            op.plan = {"expected_admission_control_sha256": "a" * 64}
            op.status = status
            with patch.object(migration, "ROOT", root):
                with self.assertRaisesRegex(RuntimeError, "exact new-start pause"):
                    op._controller()

    def test_retire_only_exact_pending_attempt_zero(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(migration, "ROOT", root):
                op = self._fixture(root, started=False)
                op.retire_old()
                db = sqlite3.connect(root / "queue/tasks.sqlite3")
                self.assertEqual(db.execute(
                    "SELECT state,attempt,pid,output_dir FROM tasks_v2"
                ).fetchone(), ("superseded_unstarted", 0, None, None))
                db.close()
                self.assertTrue((root / "reports/migration_fixture_retire.json").exists())

    def test_started_attempt_is_never_retired(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(migration, "ROOT", root):
                op = self._fixture(root, started=True)
                with self.assertRaisesRegex(RuntimeError, "started before retirement"):
                    op.retire_old()
                db = sqlite3.connect(root / "queue/tasks.sqlite3")
                self.assertEqual(db.execute(
                    "SELECT state,attempt,pid,output_dir FROM tasks_v2"
                ).fetchone(), ("running", 1, 123, "/frozen/attempt"))
                db.close()
                self.assertFalse((root / "reports/migration_fixture_retire.json").exists())


if __name__ == "__main__":
    unittest.main()
