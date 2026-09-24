import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from research.hbf_campaign.queue import DispatchQueue


class QueueTests(unittest.TestCase):
    @staticmethod
    def _fixture(root: Path) -> Path:
        configs = root / "pilot_configs"
        configs.mkdir()
        (configs / "fixture.json").write_text(json.dumps({
            "non_scientific": True, "expected_requests": 2,
            "plan_file": "/unused", "argv": [],
        }))
        return configs

    def test_second_dispatcher_cannot_take_same_lease(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            configs = self._fixture(root)
            first = DispatchQueue(mode="pilot", root=root, repo=Path.cwd(),
                                  pilot_config_dir=configs, max_workers=1,
                                  host_free_floor_bytes=0)
            try:
                with self.assertRaisesRegex(RuntimeError, "another HBF campaign dispatcher"):
                    DispatchQueue(mode="pilot", root=root, repo=Path.cwd(),
                                  pilot_config_dir=configs, max_workers=1,
                                  host_free_floor_bytes=0)
            finally:
                first.close()

    def test_same_case_id_new_config_gets_new_task_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            configs = self._fixture(root)
            first = DispatchQueue(mode="pilot", root=root, repo=Path.cwd(),
                                  pilot_config_dir=configs, max_workers=1)
            first_key = next(iter(first.entries))
            with first.db:
                first.db.execute("UPDATE tasks_v2 SET state='succeeded' WHERE run_key=?", (first_key,))
            first.close()
            config_file = configs / "fixture.json"
            config = json.loads(config_file.read_text())
            config["label"] = "changed scientific/pilot input identity"
            config_file.write_text(json.dumps(config))
            second = DispatchQueue(mode="pilot", root=root, repo=Path.cwd(),
                                   pilot_config_dir=configs, max_workers=1)
            try:
                second_key = next(iter(second.entries))
                self.assertNotEqual(first_key, second_key)
                self.assertEqual(second.db.execute("SELECT state FROM tasks_v2 WHERE run_key=?",
                                                   (first_key,)).fetchone()[0], "succeeded")
                self.assertEqual(second.db.execute("SELECT state FROM tasks_v2 WHERE run_key=?",
                                                   (second_key,)).fetchone()[0], "pending")
            finally:
                second.close()

    def test_recovery_rejects_reused_pid_and_dead_running_status(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            configs = self._fixture(root)
            queue = DispatchQueue(mode="pilot", root=root, repo=Path.cwd(),
                                  pilot_config_dir=configs, max_workers=1)
            try:
                key = next(iter(queue.entries))
                output = root / "old_attempt"
                output.mkdir()
                (output / "status.json").write_text(json.dumps({"state": "running"}))
                with queue.db:
                    queue.db.execute("""UPDATE tasks_v2 SET state='running',pid=?,
                        pid_start_ticks=1,uid=?,output_dir=?,started_epoch_s=? WHERE run_key=?""",
                        (os.getpid(), os.getuid(), str(output), time.time(), key))
                queue._recover()
                row = queue.db.execute("SELECT state,pid,reason FROM tasks_v2 WHERE run_key=?",
                                       (key,)).fetchone()
                self.assertEqual(row["state"], "failed")
                self.assertIsNone(row["pid"])
                self.assertIn("identity mismatch", row["reason"])
                self.assertEqual(json.loads((output / "status.json").read_text())["state"], "failed")
                self.assertNotIn(key, queue.active)
            finally:
                queue.close()

    def test_dead_worker_never_remains_running_with_null_pid(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            configs = self._fixture(root)
            queue = DispatchQueue(mode="pilot", root=root, repo=Path.cwd(),
                                  pilot_config_dir=configs, max_workers=1)
            try:
                key = next(iter(queue.entries))
                output = root / "dead_attempt"
                output.mkdir()
                (output / "status.json").write_text(json.dumps({"state": "running"}))
                with queue.db:
                    queue.db.execute("""UPDATE tasks_v2 SET state='running',pid=?,
                        pid_start_ticks=1,uid=?,output_dir=?,started_epoch_s=? WHERE run_key=?""",
                        (999999999, os.getuid(), str(output), time.time(), key))
                queue._recover()
                row = queue.db.execute("SELECT state,pid,reason FROM tasks_v2 WHERE run_key=?",
                                       (key,)).fetchone()
                self.assertEqual(row["state"], "failed")
                self.assertIsNone(row["pid"])
                self.assertTrue(row["reason"])
                self.assertEqual(json.loads((output / "status.json").read_text())["state"], "failed")
            finally:
                queue.close()


if __name__ == "__main__":
    unittest.main()
