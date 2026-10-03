import copy
import unittest
from check_replay import check


class ReplayContractTest(unittest.TestCase):
    def setUp(self):
        self.plan = [{'input_length': 16, 'output_length': 4} for _ in range(2)]
        self.rows = [dict(id=i, prefill_len=16, decode_len=4, completion_tokens=4,
                          error=None, ttft=.1, tpot=.02, e2e=.16) for i in range(2)]

    def test_complete(self):
        self.assertTrue(check(self.plan, self.rows)['passed'])

    def test_missing_and_duplicate(self):
        self.assertFalse(check(self.plan, self.rows[:1])['passed'])
        self.assertFalse(check(self.plan, [self.rows[0], self.rows[0]])['passed'])

    def test_disconnect_and_short_stream(self):
        for change in ({'error': 'ServerDisconnectedError', 'ttft': None},
                       {'completion_tokens': 3}, {'tpot': float('nan')}):
            rows = copy.deepcopy(self.rows)
            rows[1].update(change)
            self.assertFalse(check(self.plan, rows)['passed'])

    def test_empty_is_not_success(self):
        self.assertFalse(check([], [])['passed'])
