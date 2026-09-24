import json
import tempfile
import unittest
from pathlib import Path

from research.hbf_campaign.queue import DispatchQueue


class QueueTests(unittest.TestCase):
    def test_second_dispatcher_cannot_take_same_lease(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            configs = root / "pilot_configs"
            configs.mkdir()
            (configs / "fixture.json").write_text(json.dumps({
                "non_scientific": True, "expected_requests": 2,
                "plan_file": "/unused", "argv": [],
            }))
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


if __name__ == "__main__":
    unittest.main()
