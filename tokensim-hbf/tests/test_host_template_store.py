import os
import pickle
from pathlib import Path
import tempfile
import unittest

import numpy as np

from TokenSim.hardware.host_template_store import HostTemplateStore
from TokenSim.hardware.rank_processes import _PoolProxy


def template(index, planes=256):
    arrays = (np.arange(planes, dtype=np.int64),
              np.arange(planes, dtype=np.float64) + index / 1000.0,
              np.arange(planes, dtype=np.float64) * 1e-7)
    for array in arrays:
        array.flags.writeable = False
    return {"resources": {"bus": (index / 1000.0, 0.0, 1e-6, 0.0, 4096, 4096, 1)},
            "media": [(0, index % planes, *arrays, True, index / 1000.0)],
            "transfers": (("read", 4096, 4096, 1, 1e-5, ()),)}


def assert_template(test, actual, expected):
    test.assertEqual(actual["resources"], expected["resources"])
    test.assertEqual(actual["transfers"], expected["transfers"])
    test.assertEqual(len(actual["media"]), len(expected["media"]))
    for a, b in zip(actual["media"], expected["media"]):
        test.assertEqual(a[:2], b[:2])
        test.assertEqual(a[5:], b[5:])
        for x, y in zip(a[2:5], b[2:5]):
            test.assertEqual(x.dtype, y.dtype)
            test.assertEqual(x.shape, y.shape)
            test.assertEqual(x.tobytes(), y.tobytes())
            test.assertFalse(x.flags.writeable)


class ScriptedPipe:
    def __init__(self):
        self.requests = []
        self.replies = []
    def send(self, value):
        self.requests.append(value)
    def recv(self):
        return self.replies.pop(0)


class TemplateStoreTest(unittest.TestCase):
    def test_spill_preserves_history_bits_and_numeric_identity(self):
        with tempfile.TemporaryDirectory() as root:
            store = HostTemplateStore(max_entries=2, max_bytes=20000, root=root)
            expected = {}
            for i in range(80):
                key = (1, ("read", i, None))
                value = template(i)
                expected[key] = value
                store[key] = value
                self.assertLessEqual(len(store.hot), 2)
                self.assertLessEqual(store.resident_bytes, 20000)
            self.assertGreater(store.spills, 0)
            for key, value in expected.items():
                self.assertIn(key, store)
                assert_template(self, store[key], value)
            key = (1, ("read", 0, None))
            store[key] = template(900)
            store[(1, ("read", 81, None))] = template(81)
            store[(1, ("read", 82, None))] = template(82)
            assert_template(self, store[(1.0, ("read", False, None))], template(900))
            self.assertNotIn((1, ("read", -1, None)), store)
            with self.assertRaises(KeyError):
                store[(1, ("read", -1, None))]
            self.assertLessEqual(store.resident_bytes, 20000)
            store.close()

    def test_oversized_template_retained_on_disk(self):
        with tempfile.TemporaryDirectory() as root:
            store = HostTemplateStore(max_entries=1, max_bytes=1, root=root)
            expected = template(3)
            store[(1, ("read", 3))] = expected
            self.assertEqual(store.resident_bytes, 0)
            assert_template(self, store[(1, ("read", 3))], expected)
            self.assertEqual(store.resident_bytes, 0)
            store.close()

    def test_proxy_protocol_and_stale_local_history_unchanged(self):
        with tempfile.TemporaryDirectory() as root:
            old_env = dict(os.environ)
            try:
                os.environ["TOKENSIM_HOST_TEMPLATE_STORE"] = "memory"
                baseline = _PoolProxy(ScriptedPipe(), 0)
                os.environ["TOKENSIM_HOST_TEMPLATE_STORE"] = "disk"
                os.environ["TOKENSIM_HOST_TEMPLATE_SPILL_ROOT"] = root
                candidate = _PoolProxy(ScriptedPipe(), 0)
                candidate.local.max_entries = 1
                for proxy in (baseline, candidate):
                    proxy.begin(0)
                    proxy.pipe.replies.append(("ok", None))
                    proxy.put(1, ("read", 1), template(1))
                    proxy.pipe.replies.append(("ok", None))
                    proxy.put(1, ("read", 2), template(2))
                    # Coordinator can evict/recreate key1 with a new template.
                    # Old code still uses its historical LOCAL key1 payload.
                    proxy.pipe.replies.append(("hit_local", None))
                    actual = proxy.get(1, ("read", 1))
                    assert_template(self, actual, template(1))
                    proxy.pipe.replies.append(("miss", None))
                    self.assertIsNone(proxy.get(1, ("read", 3)))
                    proxy.pipe.replies.append(("hit", template(3)))
                    assert_template(self, proxy.get(1, ("read", 3)), template(3))
                    proxy.done()
                self.assertEqual(pickle.dumps(baseline.pipe.requests, protocol=5),
                                 pickle.dumps(candidate.pipe.requests, protocol=5))
                candidate.local.close()
            finally:
                os.environ.clear()
                os.environ.update(old_env)


if __name__ == "__main__":
    unittest.main()
