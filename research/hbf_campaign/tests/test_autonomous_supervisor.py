"""Autonomous status/control fixtures do not touch a live dispatcher."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from research.hbf_campaign.autonomous_supervisor import (
    Config, PHASES, Supervisor,
)


class AutonomousSupervisorTests(unittest.TestCase):
    def test_512_wave_status_and_low_disk_keep_frozen_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "queue").mkdir()
            (root / "reports").mkdir()
            (root / "releases/control").mkdir(parents=True)
            inventory = root / "reports/inventory.json"
            cases = []
            for phase in PHASES:
                for index in range(128):
                    key = hashlib.sha256(f"{phase}:{index}".encode()).hexdigest()
                    cases.append({
                        "case_id": f"{phase}-{index}", "phase": phase,
                        "run_key": key,
                    })
            inventory.write_text(json.dumps({
                "registry_sha256": "a" * 64, "cases": cases,
            }))
            db = sqlite3.connect(root / "queue/tasks.sqlite3")
            db.execute("""CREATE TABLE tasks_v2 (
                run_key TEXT PRIMARY KEY, state TEXT, attempt INTEGER,
                output_dir TEXT, reason TEXT
            )""")
            for index, case in enumerate(cases):
                state = "running" if index == 0 else "failed" if index == 1 else "pending"
                db.execute("INSERT INTO tasks_v2 VALUES (?,?,?,?,?)",
                           (case["run_key"], state, int(state != "pending"),
                            "/saved/attempt" if state != "pending" else None,
                            "fixture failure" if state == "failed" else None))
            db.commit()
            db.close()
            (root / "queue/dispatcher_status.json").write_text(json.dumps({
                "batch_registry_sha256": "a" * 64,
                "mem_available_bytes": 100_000_000_000,
                "committed_bytes_total": 100_000_000_000,
                "stale_worker_alerts": {},
            }))
            cfg = Config(
                root=root,
                controller_release=root / "releases/control",
                collector_release=root / "releases/control",
                inventory_file=inventory,
                inventory_sha256=hashlib.sha256(inventory.read_bytes()).hexdigest(),
                python=Path("/usr/bin/python3"),
                collector_output_dir=root / "reports/autonomous_results",
                output_dir=root / "reports/autonomous_supervisor",
                poll_s=30, collector_interval_s=900,
                collector_timeout_s=300, restart_backoff_s=60,
                config_sha256="b" * 64,
            )
            supervisor = Supervisor(cfg)
            with (patch.object(supervisor, "_dispatcher", return_value=None),
                  patch("research.hbf_campaign.autonomous_supervisor.shutil.disk_usage",
                        return_value=SimpleNamespace(free=30 * 1024**3))):
                status = supervisor.run_once(manage_dispatcher=False, collect=False)
            self.assertEqual(status["phase_order"], list(PHASES))
            self.assertEqual(status["phase_states"][PHASES[0]],
                             {"running": 1, "failed": 1, "pending": 126})
            self.assertEqual(status["terminal_count"], 1)
            self.assertEqual(status["failures"][0]["case_id"], f"{PHASES[0]}-1")
            self.assertTrue((cfg.output_dir / "latest.json").is_file())
            self.assertTrue((cfg.output_dir / "progress.md").is_file())
            with patch("research.hbf_campaign.autonomous_supervisor.subprocess.Popen") as launch:
                launch.return_value.communicate.return_value = ("reviewed", "")
                launch.return_value.returncode = 0
                supervisor._collect(now=1_000.0, terminal=1,
                                    inventory_matches=True, disk_free=30 * 1024**3)
                command = launch.call_args.args[0]
                self.assertIn("--report-dir", command)
                self.assertEqual(
                    command[command.index("--report-dir") + 1],
                    str(cfg.collector_output_dir),
                )
                self.assertEqual(supervisor.last_terminal_count, 1)
            with (patch.object(supervisor, "_dispatcher", return_value=None),
                  patch("research.hbf_campaign.autonomous_supervisor.shutil.disk_usage",
                        return_value=SimpleNamespace(free=1_000_000_000)),
                  patch.object(supervisor, "_spawn_dispatcher") as spawn):
                low = supervisor.run_once(manage_dispatcher=False, collect=False)
            spawn.assert_not_called()
            self.assertTrue(any("below 20 GiB" in item for item in low["alerts"]))
            self.assertEqual(low["phase_states"][PHASES[0]],
                             {"running": 1, "failed": 1, "pending": 126})
            # A review receipt can unblock verified local archiving even while
            # the queue disk floor correctly stops new scientific workers.
            supervisor.last_collector_epoch_s = 0
            with (patch.object(supervisor, "_dispatcher", return_value=None),
                  patch("research.hbf_campaign.autonomous_supervisor.shutil.disk_usage",
                        return_value=SimpleNamespace(free=1_000_000_000)),
                  patch("research.hbf_campaign.autonomous_supervisor.subprocess.Popen") as launch):
                launch.return_value.communicate.return_value = ("reviewed", "")
                launch.return_value.returncode = 0
                low_review = supervisor.run_once(manage_dispatcher=False, collect=True)
            launch.assert_called_once()
            self.assertTrue(any("below 20 GiB" in item for item in low_review["alerts"]))

    def test_user_service_unit_targets_process_only(self):
        template = (Path(__file__).resolve().parents[1]
                    / "systemd/hbf-arch-autonomous.service.template").read_text()
        self.assertIn("KillMode=process", template)
        self.assertIn("Restart=on-failure", template)
        self.assertNotIn("MemoryMax=", template)
        self.assertNotIn("CPUQuota=", template)


if __name__ == "__main__":
    unittest.main()
