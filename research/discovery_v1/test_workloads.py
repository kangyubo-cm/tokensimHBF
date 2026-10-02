import copy, unittest
from research.discovery_v1.workloads import axis_points,transform_context,transform_arrival,NATIVE_LIMITS
class WorkloadInvariantTests(unittest.TestCase):
    def setUp(self):
        self.rows=[{"chat_id":i,"parent_chat_id":i-1,"input_length":128+i*17,"output_length":50+i*3,"hash_ids":[i]*20,"timestamp":i/4,"discovery_original_timestamp":[0,.1,.5,1.8][i],"discovery_source_ordinal":100+i} for i in range(4)]
    def test_two_axes_not_cartesian_and_shared_point_once(self):
        for reduced,n in [(True,6),(False,12)]:
            points=axis_points(reduced);self.assertEqual(len(points),n)
            self.assertEqual(sum(x["context_tokens"]==262144 and x["qps"]==4 for x in points),1)
            self.assertTrue(all(x["qps"]==4 or x["context_tokens"]==262144 for x in points))
    def test_context_scales_inputs_not_outputs_or_sessions(self):
        old=copy.deepcopy(self.rows);rows,scale=transform_context(self.rows,32768,"a")
        self.assertEqual(self.rows,old)
        for a,b in zip(old,rows):
            self.assertEqual(a["output_length"],b["output_length"]);self.assertEqual(a["parent_chat_id"],b["parent_chat_id"])
            self.assertLess(abs(b["input_length"]-a["input_length"]*scale),1.01)
            self.assertLessEqual(b["input_length"]+b["output_length"],32768)
        self.assertEqual(rows,transform_context(self.rows,32768,"a")[0])
    def test_bursts_change_instantaneous_not_mean_load(self):
        smooth,a=transform_arrival(self.rows,4,"smooth");burst,b=transform_arrival(self.rows,4,"bursty",2)
        self.assertEqual(a["measurement_arrival_window_s"],b["measurement_arrival_window_s"]);self.assertEqual(a["mean_qps"],b["mean_qps"])
        self.assertEqual(burst[0]["timestamp"],burst[1]["timestamp"]);self.assertLess(smooth[0]["timestamp"],smooth[1]["timestamp"])
        original,_=transform_arrival(self.rows,4,"original");self.assertAlmostEqual((original[2]["timestamp"]-original[1]["timestamp"])/(original[1]["timestamp"]-original[0]["timestamp"]),4)
    def test_never_truncate_output_to_force_fit(self):
        with self.assertRaises(ValueError):transform_context(self.rows,50,"a")
