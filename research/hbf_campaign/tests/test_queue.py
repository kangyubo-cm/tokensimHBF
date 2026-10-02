import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from research.hbf_campaign.queue import Active, AdmissionHeld, DispatchQueue, MATURE_AFTER_S, PHASE_ORDER, _process_identity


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

    def test_exact_admission_hold_preserves_running_and_prioritizes_p2_before_p3(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            configs = root / "pilot_configs"
            configs.mkdir()
            for name in ("held_p1", "running", "old_p3", "new_p2"):
                (configs / f"{name}.json").write_text(json.dumps({
                    "non_scientific": True, "expected_requests": 1,
                    "plan_file": "/unused", "argv": [], "label": name,
                }))
            queue = DispatchQueue(mode="pilot", root=root, repo=Path.cwd(),
                                  pilot_config_dir=configs, max_workers=1)
            try:
                by_id = {item["case_id"]: key for key, item in queue.entries.items()}
                held = by_id["held_p1"]
                running = by_id["running"]
                p2 = by_id["new_p2"]
                p3 = by_id["old_p3"]
                for key, priority, batch in (
                    (held, 1, 0), (running, 1, 0), (p2, 2, 3), (p3, 3, 1)
                ):
                    queue.entries[key]["priority"] = priority
                    queue.entries[key]["batch_order"] = batch
                with queue.db:
                    queue.db.execute(
                        "UPDATE tasks_v2 SET state='running',attempt=1,pid=? WHERE run_key=?",
                        (os.getpid(), running))
                hold_file = root / "queue" / "admission_holds.json"
                hold_file.write_text(json.dumps({
                    "schema_version": "hbf-admission-holds-v1",
                    "hold_run_keys": [held], "reason": "fixture known-invalid science",
                }))
                new_key = "f" * 64
                queue.entries[new_key] = {
                    **queue.entries[held], "case_id": "held_p1",
                    "priority": 1, "batch_order": 4,
                }
                with queue.db:
                    queue.db.execute(
                        """INSERT INTO tasks_v2
                        (run_key,case_id,mode,manifest_file_sha256,
                         configuration_sha256,code_commit,model_id,
                         priority,ordinal,state,attempt)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                        (new_key, "held_p1", "pilot", None, "e" * 64,
                         "d" * 40, "held_p1", 1, 10, "pending", 0))
                self.assertEqual(queue._dispatchable_pending(), [new_key, p2, p3])
                with self.assertRaisesRegex(RuntimeError, "admission hold"):
                    queue._start(held, 1_000_000_000)
                state = queue.db.execute(
                    "SELECT state,attempt,pid FROM tasks_v2 WHERE run_key=?",
                    (running,)).fetchone()
                self.assertEqual(tuple(state), ("running", 1, os.getpid()))
                self.assertEqual(queue.db.execute(
                    "SELECT attempt FROM tasks_v2 WHERE run_key=?",
                    (held,)).fetchone()[0], 0)
                hold_file.unlink()
                selected_before_late_hold = queue._dispatchable_pending()
                self.assertEqual(selected_before_late_hold[0], held)
                hold_file.write_text(json.dumps({
                    "schema_version": "hbf-admission-holds-v1",
                    "hold_run_keys": [held],
                }))
                with self.assertRaises(AdmissionHeld):
                    queue._start(selected_before_late_hold[0], 1_000_000_000)
                self.assertEqual(queue.db.execute(
                    "SELECT state,attempt FROM tasks_v2 WHERE run_key=?",
                    (held,)).fetchone()[:], ("pending", 0))
                with (patch.object(queue, "_dispatchable_pending", return_value=[held]),
                      patch.object(queue, "_pending", return_value=[]),
                      patch.object(queue, "_monitor"),
                      patch.object(queue, "_refresh_batch_registry"),
                      patch.object(queue, "_heartbeat"),
                      patch.object(queue, "_can_start", return_value=(True, 1_000_000_000))):
                    queue.run()  # The late hold is skipped, not a controller crash.
                hold_file.write_text("{broken json")
                self.assertEqual(queue._dispatchable_pending(), [])
                self.assertTrue(queue.admission_holds_error)
                self.assertEqual(queue.db.execute(
                    "SELECT state FROM tasks_v2 WHERE run_key=?",
                    (running,)).fetchone()[0], "running")
            finally:
                queue.close()

    def test_four_phase_order_precedes_priority_and_later_phase_fills_idle_slots(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            configs = root / "pilot_configs"
            configs.mkdir()
            names = ("h100_off_p2", "h100_off_p3", "h100_on_p1",
                     "b200_off_p1", "b200_on_p1")
            for name in names:
                (configs / f"{name}.json").write_text(json.dumps({
                    "non_scientific": True, "expected_requests": 1,
                    "plan_file": "/unused", "argv": [],
                }))
            queue = DispatchQueue(mode="pilot", root=root, repo=Path.cwd(),
                                  pilot_config_dir=configs, max_workers=1)
            try:
                by_name = {entry["case_id"]: key for key, entry in queue.entries.items()}
                for name, priority, phase in (
                    ("h100_off_p2", 2, 0), ("h100_off_p3", 3, 0),
                    ("h100_on_p1", 1, 1), ("b200_off_p1", 1, 2),
                    ("b200_on_p1", 1, 3),
                ):
                    queue.entries[by_name[name]]["priority"] = priority
                    queue.entries[by_name[name]]["phase_order"] = phase
                self.assertEqual(
                    tuple(sorted(PHASE_ORDER, key=PHASE_ORDER.get)),
                    ("b200_prefix_off_v1", "h100_prefix_off_v1",
                     "h100_prefix_on_v1", "b200_prefix_on_v1"),
                )
                self.assertEqual(
                    [queue.entries[key]["case_id"] for key in queue._pending()],
                    list(names),
                )
                with queue.db:
                    for name in ("h100_off_p2", "h100_off_p3"):
                        queue.db.execute(
                            "UPDATE tasks_v2 SET state='running',attempt=1 WHERE run_key=?",
                            (by_name[name],),
                        )
                self.assertEqual(
                    [queue.entries[key]["case_id"] for key in queue._pending()],
                    list(names[2:]),
                )
            finally:
                queue.close()

    def test_formal_wave_finishes_before_next_wave_admission(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            configs = root / "pilot_configs"
            configs.mkdir()
            for name in ("b200_off_a", "b200_off_b", "h100_off", "h100_on", "b200_on"):
                (configs / f"{name}.json").write_text(json.dumps({
                    "non_scientific": True, "expected_requests": 1,
                    "plan_file": "/unused", "argv": [], "label": name,
                }))
            queue = DispatchQueue(mode="pilot", root=root, repo=Path.cwd(),
                                  pilot_config_dir=configs, max_workers=1)
            try:
                keys = {v["case_id"]: k for k, v in queue.entries.items()}
                for name, phase in (("b200_off_a", 0), ("b200_off_b", 0),
                                    ("h100_off", 1), ("h100_on", 2), ("b200_on", 3)):
                    queue.entries[keys[name]]["phase_order"] = phase
                queue.mode = "formal"
                with queue.db:
                    queue.db.execute("UPDATE tasks_v2 SET mode='formal'")
                    queue.db.execute("UPDATE tasks_v2 SET state='running' WHERE run_key=?",
                                     (keys["b200_off_a"],))
                self.assertEqual(queue._dispatchable_pending(), [keys["b200_off_b"]])
                with queue.db:
                    queue.db.execute("UPDATE tasks_v2 SET state='running' WHERE run_key=?",
                                     (keys["b200_off_b"],))
                self.assertEqual(queue._dispatchable_pending(), [])
                for name, terminal in (("b200_off_a", "succeeded"), ("b200_off_b", "failed")):
                    with queue.db:
                        queue.db.execute("UPDATE tasks_v2 SET state=? WHERE run_key=?",
                                         (terminal, keys[name]))
                # A failure remains reported, but does not require GPT to unblock later waves.
                self.assertEqual(queue._dispatchable_pending(), [keys["h100_off"]])
                for name, following in (("h100_off", "h100_on"), ("h100_on", "b200_on")):
                    with queue.db:
                        queue.db.execute("UPDATE tasks_v2 SET state='succeeded' WHERE run_key=?",
                                         (keys[name],))
                    self.assertEqual(queue._dispatchable_pending(), [keys[following]])
            finally:
                queue.close()

    def test_mature_progress_uses_saved_peak_without_permanent_startup_floor(self):
        queue = object.__new__(DispatchQueue)
        queue.mode = "formal"
        queue.root = Path.cwd()
        queue.max_workers = 50
        queue.min_free_disk_bytes = 0
        queue.admission_control_state = "open"
        queue.ram_budget_bytes = 1_500_000_000
        queue.host_free_floor_bytes = 0
        queue.stale_progress_s = 900
        queue.active = {}
        queue._reservation = lambda key: 1_000_000_000
        now = time.time()
        active = Active(
            "a" * 64, "fixture", os.getpid(), 1, os.getuid(), None,
            Path("/unused"), Path("/unused"), 1_000_000_000,
            now - MATURE_AFTER_S - 1,
            max_observed_rss_bytes=200_000_000,
            progress_mtime_s=now - 1, progress_events=10,
        )
        queue.active[active.run_key] = active
        with (patch("research.hbf_campaign.queue._rss_bytes", return_value=0),
              patch("research.hbf_campaign.queue._mem_available_bytes",
                    return_value=2_000_000_000)):
            self.assertEqual(queue._active_commitment(active, now=now),
                             (250_000_000, True))
            self.assertEqual(queue._can_start("next"), (True, 1_000_000_000))
            active.progress_mtime_s = now - 901
            self.assertEqual(queue._active_commitment(active, now=now),
                             (1_000_000_000, False))
            self.assertEqual(queue._can_start("next"), (False, 1_000_000_000))
            active.progress_mtime_s = now
            active.max_observed_rss_bytes = 1_300_000_000
            self.assertEqual(queue._active_commitment(active, now=now),
                             (1_625_000_000, True))
            self.assertEqual(queue._can_start("next"), (False, 1_000_000_000))

    def test_stale_formal_validation_alerts_without_signals_and_pilot_timeout_remains(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            configs = self._fixture(root)
            queue = DispatchQueue(mode="pilot", root=root, repo=Path.cwd(),
                                  pilot_config_dir=configs, max_workers=1,
                                  timeout_s=86400, stale_progress_s=900)
            try:
                key = next(iter(queue.entries))
                output = root / "completed_engine"
                (output / "engine").mkdir(parents=True)
                (output / "engine" / "result_4.0.json").write_text("{}")
                (output / "event_counts.json").write_text("{}")
                progress = output / "progress.json"
                progress.write_text(json.dumps({"events": 10, "peak_rss_kib": 1}))
                os.utime(progress, (time.time() - 3600,) * 2)
                active = Active(key, "fixture", os.getpid(), 1, os.getuid(), None,
                                output, root / "absent_lease.json", 1_000_000_000,
                                time.time() - 90000)
                queue.active[key] = active
                with queue.db:
                    queue.db.execute(
                        "UPDATE tasks_v2 SET state='running',attempt=1,pid=?,output_dir=? WHERE run_key=?",
                        (active.pid, str(output), key))
                with (patch.object(queue, "_matches_task", return_value=True),
                      patch("research.hbf_campaign.queue._alive", return_value=True),
                      patch.object(queue, "_signal_verified", return_value=True) as send):
                    queue.mode = "formal"
                    queue._monitor()
                    send.assert_not_called()
                    self.assertEqual(queue.stale_worker_alerts[key]["stage_hint"], "output_validation")
                    self.assertEqual(queue.db.execute(
                        "SELECT state,attempt,pid,output_dir FROM tasks_v2 WHERE run_key=?", (key,)
                    ).fetchone()[:], ("running", 1, active.pid, str(output)))
                    queue._heartbeat()
                    heartbeat = json.loads((root / "queue" / "dispatcher_status.json").read_text())
                    self.assertEqual(heartbeat["stale_worker_policy"], "alert_only")
                    self.assertEqual(heartbeat["stale_worker_alerts"][key]["action"],
                                     "preserve_worker_manager_review_required")
                    # Also do not mistake a long CPU simulation for a dead job.
                    (output / "event_counts.json").unlink()
                    queue._monitor()
                    send.assert_not_called()
                    self.assertEqual(queue.stale_worker_alerts[key]["stage_hint"],
                                     "simulation_or_finalization")
                    os.utime(progress, None)
                    queue._monitor()
                    self.assertEqual(queue.stale_worker_alerts, {})
                    os.utime(progress, (time.time() - 3600,) * 2)
                    queue.mode = "pilot"
                    queue._monitor()
                    self.assertEqual(send.call_args.args[1], signal.SIGTERM)
                    active.termination_sent_epoch_s = time.time() - 121
                    queue._monitor()
                    self.assertEqual(send.call_args.args[1], signal.SIGKILL)
            finally:
                queue.close()

    def test_low_home_disk_blocks_new_start_and_publishes_alert(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            configs = self._fixture(root)
            queue = DispatchQueue(
                mode="pilot", root=root, repo=Path.cwd(),
                pilot_config_dir=configs, max_workers=1,
                min_free_disk_bytes=20 * 1024**3,
                host_free_floor_bytes=0,
            )
            try:
                key = next(iter(queue.entries))
                with (patch("research.hbf_campaign.queue._mem_available_bytes",
                            return_value=100_000_000_000),
                      patch("research.hbf_campaign.queue.shutil.disk_usage",
                            return_value=SimpleNamespace(free=1_000_000_000))):
                    self.assertEqual(queue._can_start(key)[0], False)
                    queue._heartbeat()
                    status = json.loads((root / "queue/dispatcher_status.json").read_text())
                    self.assertEqual(status["disk_admission"],
                                     "blocked_new_starts_preserve_workers_and_outputs")
                    self.assertEqual(queue.db.execute(
                        "SELECT state,attempt FROM tasks_v2 WHERE run_key=?", (key,)
                    ).fetchone()[:], ("pending", 0))
                with (patch("research.hbf_campaign.queue._mem_available_bytes",
                            return_value=100_000_000_000),
                      patch("research.hbf_campaign.queue.shutil.disk_usage",
                            return_value=SimpleNamespace(free=30 * 1024**3))):
                    self.assertTrue(queue._can_start(key)[0])
            finally:
                queue.close()

    def test_operator_pause_holds_only_new_starts_until_resumed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            queue = DispatchQueue(
                mode="pilot", root=root, repo=Path.cwd(),
                pilot_config_dir=self._fixture(root), max_workers=1,
            )
            try:
                key = next(iter(queue.entries))
                control = root / "queue/admission_control.json"
                queue._refresh_admission_control()
                self.assertEqual(queue.admission_control_state, "open")
                for allow, state in (
                    (False, "paused_by_operator"),
                    (True, "open"),
                ):
                    control.write_text(json.dumps({
                        "schema_version": "hbf-admission-control-v1",
                        "allow_new_starts": allow,
                    }))
                    pending = queue._dispatchable_pending()
                    self.assertEqual(pending, [key] if state == "open" else [])
                    self.assertEqual(queue.admission_control_state, state)
                    self.assertEqual(queue.db.execute(
                        "SELECT state,attempt FROM tasks_v2 WHERE run_key=?", (key,)
                    ).fetchone()[:], ("pending", 0))
                control.write_text("{broken")
                self.assertEqual(queue._dispatchable_pending(), [])
                self.assertEqual(queue.admission_control_state,
                                 "invalid_file_new_starts_blocked")
            finally:
                queue.close()

    def test_formal_worker_cap_is_50(self):
        with self.assertRaisesRegex(ValueError, "formal <=50"):
            DispatchQueue(mode="formal", root=Path.cwd(), max_workers=51)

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

    def test_handoff_keeps_old_pid_and_attempt_then_starts_only_new_batch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            approvals = root / "approvals"
            queue_dir = root / "queue"
            approvals.mkdir()
            queue_dir.mkdir()
            repos = [root / "repo_old", root / "repo_new"]
            for repo in repos:
                repo.mkdir()
            commits = {str(repos[0]): "1" * 40, str(repos[1]): "2" * 40}
            descriptors = []
            for index, cid in enumerate(("old", "new")):
                manifest = root / f"manifest_{cid}.json"
                approval = approvals / f"approved_{cid}.json"
                manifest.write_text(json.dumps({"campaign_id": "fixture", "phase": cid,
                                                "cases": [{"case_id": cid, "priority": 1,
                                                           "configuration_sha256": str(index + 3) * 64,
                                                           "code": {"commit": commits[str(repos[index])]},
                                                           "model": {"id": "M4"}}]}))
                approval.write_text(json.dumps({"allowed_case_ids": [cid]}))
                descriptors.append({"repo": str(repos[index]),
                                    "manifest": str(manifest), "approval": str(approval)})
            registry = queue_dir / "batches.json"
            registry.write_text(json.dumps({"schema_version": "hbf-batch-registry-v1",
                                            "batches": descriptors[:1]}))

            def fake_git(repo, *args):
                return commits[str(repo)] if args == ("rev-parse", "HEAD") else ""

            old_process = None
            new_process = None
            with (patch.object(Path, "is_relative_to", return_value=True),
                  patch("research.hbf_campaign.queue.validate_manifest", return_value=[]),
                  patch("research.hbf_campaign.queue.validate_case", return_value=[]),
                  patch("research.hbf_campaign.queue.approval_errors", return_value=[]),
                  patch("research.hbf_campaign.queue._git", side_effect=fake_git)):
                first = DispatchQueue(mode="formal", root=root, batch_registry=registry,
                                      max_workers=2, host_free_floor_bytes=0,
                                      ram_budget_bytes=4_000_000_000,
                                      initial_reservation_bytes=1_000_000_000)
                old_key = next(iter(first.entries))
                old_output = root / "results" / "old" / old_key / "attempt-0001"
                old_output.mkdir(parents=True)
                old_process = subprocess.Popen([
                    sys.executable, "-c", "import time;time.sleep(60)",
                    "research.hbf_campaign.run_case", "--mode", "formal",
                    "--output", str(old_output),
                ], start_new_session=True)
                ticks, uid, _ = _process_identity(old_process.pid)
                with first.db:
                    first.db.execute("""UPDATE tasks_v2 SET state='running',attempt=1,
                        pid=?,pid_start_ticks=?,uid=?,output_dir=?,started_epoch_s=?
                        WHERE run_key=?""",
                        (old_process.pid, ticks, uid, str(old_output), time.time(), old_key))
                first.close()  # Dispatcher leaves the worker alive.
                second = DispatchQueue(mode="formal", root=root, batch_registry=registry,
                                       max_workers=2, host_free_floor_bytes=0,
                                       ram_budget_bytes=4_000_000_000,
                                       initial_reservation_bytes=1_000_000_000)
                try:
                    self.assertIn(old_key, second.active)
                    registry.write_text(json.dumps({"schema_version": "hbf-batch-registry-v1",
                                                    "batches": descriptors}))
                    second._refresh_batch_registry()
                    new_keys = [key for key in second.entries if key != old_key]
                    self.assertEqual(len(new_keys), 1)
                    new_key = new_keys[0]
                    self.assertIn(old_key, second.active)
                    self.assertEqual(second.active[old_key].pid, old_process.pid)
                    self.assertIsNone(second.active[old_key].process)
                    self.assertEqual(second.db.execute("SELECT attempt FROM tasks_v2 WHERE run_key=?",
                                                      (old_key,)).fetchone()[0], 1)
                    real_popen = subprocess.Popen

                    def spawn_dummy(command, **kwargs):
                        return real_popen([sys.executable, "-c", "import time;time.sleep(60)",
                                           *command], start_new_session=True)

                    with patch("research.hbf_campaign.queue.subprocess.Popen", side_effect=spawn_dummy):
                        second._start(new_key, 1_000_000_000)
                    new_process = second.active[new_key].process
                    self.assertEqual(second.active[old_key].pid, old_process.pid)
                    self.assertEqual(second.db.execute("SELECT attempt FROM tasks_v2 WHERE run_key=?",
                                                      (old_key,)).fetchone()[0], 1)
                    self.assertEqual(second.db.execute("SELECT attempt FROM tasks_v2 WHERE run_key=?",
                                                      (new_key,)).fetchone()[0], 1)
                    self.assertNotEqual(second.active[new_key].pid, old_process.pid)
                finally:
                    second.close()
            for process in (old_process, new_process):
                if process is not None and process.poll() is None:
                    process.send_signal(signal.SIGTERM)
                    process.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
