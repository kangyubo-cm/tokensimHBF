import unittest
from research.hbf_campaign.static_p1.queue import held_case_ids,priority_cpu_plan

class DeadlineQueue(unittest.TestCase):
    def setUp(self):
        self.manifest={'cases':[{'case_id':'a','model':'M1','architecture':'A3'},{'case_id':'b','model':'M3','architecture':'A1'},{'case_id':'c','model':'M1','architecture':'A2'},{'case_id':'d','model':'M6','architecture':'A3'}]}
        self.state={'entries':{x:{'case_id':x,'state':'running','pid':10+i} for i,x in enumerate('abcd')}}
        self.policy={'enabled':True,'priority_models':['M1','M3'],'priority_architectures':['A1','A3'],'one_worker_per_core':True,'max_priority_physical_cores':3,'physical_core_groups':[[0,4],[1,5],[2,6],[3,7]]}
        self.amendment={'active_case_ids':list('abcd'),'defer_until_priority_complete':{'priority_models':['M1','M3'],'priority_architectures':['A1','A3'],'deferred_models':['M6']}}
    def test_holds_m6_but_not_priority_or_other_models(self):self.assertEqual(held_case_ids(self.manifest,self.state,self.amendment),{'d'})
    def test_release_after_priority_terminal_without_waiting_for_a2(self):
        self.state['entries']['a']['state']='reviewed';self.state['entries']['b']['state']='failed'
        self.assertEqual(held_case_ids(self.manifest,self.state,self.amendment),set())
    def test_disjoint_dedicated_physical_cores(self):
        masks=priority_cpu_plan(self.manifest,self.state,self.policy)
        self.assertEqual(masks[10],{0});self.assertEqual(masks[11],{1})
        self.assertEqual(masks[12],{2,3,6,7});self.assertEqual(masks[13],{2,3,6,7})
    def test_no_policy_preserves_existing_behavior(self):self.assertEqual(held_case_ids(self.manifest,self.state,None),set())

    def test_bundle_reserves_multiple_cpus_before_children_start(self):
        self.state['entries']={'a':{'case_id':'a','state':'running','pid':-1,'host_slots':2,'output':'/nonexistent/owned/test'}}
        masks=priority_cpu_plan(self.manifest,self.state,self.policy)
        self.assertEqual(masks[-1],{0,1})
