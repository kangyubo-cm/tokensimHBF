import unittest
from research.discovery_v1.queue import validate_binding,priority
class QueueRulesTests(unittest.TestCase):
 def test_wrong_or_unvalidated_model_never_launched(self):
  case={"model_key":"M6_KIMI_K3"}
  for binding in [{"model_key":"M6"},{"model_key":"M6_KIMI_K3","validated":False}]:
   with self.assertRaises(ValueError):validate_binding(binding,case)
 def test_oneM_point_cannot_block_first_anchors(self):
  base={"model_key":"M2","QPS":4,"arrival_pattern":"original"}
  self.assertLess(priority({**base,"context_tokens":32768}),priority({**base,"context_tokens":1048576}))
