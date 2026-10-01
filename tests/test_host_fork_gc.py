import gc, os, unittest
from unittest.mock import patch
from TokenSim.hardware.host_fork_gc import start_process
class ForkGCStateTests(unittest.TestCase):
    def test_parent_state_restored_after_fork(self):
        class Process:
            def start(self):self.during=(gc.isenabled(),gc.get_freeze_count())
        for state in [True,False]:
            (gc.enable if state else gc.disable)();p=Process()
            with patch.dict(os.environ,{"TOKENSIM_HOST_FORK_GC_FREEZE":"1"}):start_process(p)
            self.assertFalse(p.during[0]);self.assertGreater(p.during[1],0)
            self.assertEqual(gc.isenabled(),state);self.assertEqual(gc.get_freeze_count(),0)
        gc.enable()
    def test_error_and_disabled_path(self):
        class Process:
            def start(self):raise RuntimeError("test")
        for flag in ["0","1"]:
            gc.enable()
            with patch.dict(os.environ,{"TOKENSIM_HOST_FORK_GC_FREEZE":flag}):
                with self.assertRaises(RuntimeError):start_process(Process())
            self.assertTrue(gc.isenabled());self.assertEqual(gc.get_freeze_count(),0)
