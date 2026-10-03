import unittest,tempfile,json,hashlib
from pathlib import Path
from .queue import selected_cases,case_phase,selected_entries,add_manifests,initial_reservation_bytes,sync_external,priority_cpu_plan,mature_reservations
class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.cases=[{'case_id':model+'-'+str(i),'model':model,'batch':1 if model in ['M1','M2','M3','M4'] else 2} for model in ['M1','M2','M3','M4','M5','M6'] for i in range(8)]
        self.manifest={'cases':self.cases,'smoke_ids':[]}
        self.active=[c['case_id'] for c in self.cases if c['model']!='M2']
        self.amend={'mode':'merged_formal','active_case_ids':self.active,'priority_case_ids':self.active,'excluded_models':['M2']}
    def test_scope_excludes_m2_and_releases_future_now(self):
        selected=selected_cases(self.manifest,'formal_active',self.amend)
        self.assertEqual(len(selected),40)
        self.assertEqual(sum(c['batch']==2 for c in selected),16)
        self.assertNotIn('M2',{c['model'] for c in selected})
    def test_existing_workers_keep_keys_and_cancelled_do_not_block(self):
        entries={}
        for c in self.cases:
            phase=case_phase(c,'formal_active');entries[phase+':'+c['case_id']]={'phase':phase,'case_id':c['case_id'],'state':'cancelled_by_user' if c['model']=='M2' else 'reviewed'}
        selected=selected_cases(self.manifest,'formal_active',self.amend)
        actual=selected_entries({'entries':entries},selected,'formal_active')
        self.assertEqual(len(actual),40);self.assertTrue(all(e['state']=='reviewed' for e in actual))
        self.assertEqual(case_phase(self.cases[0],'formal_active'),'formal32')
        self.assertEqual(case_phase(self.cases[-1],'formal_active'),'followup16')
    def test_duplicate_priority_rejected(self):
        self.amend['priority_case_ids']=self.active[:-1]+[self.active[0]]
        with self.assertRaises(ValueError):selected_cases(self.manifest,'formal_active',self.amend)
    def test_legacy_stage_selection_unchanged(self):
        self.assertEqual(len(selected_cases(self.manifest,'formal32')),32)
        self.assertEqual(len(selected_cases(self.manifest,'followup16')),16)
    def test_ssd_addition_follows_existing40_and_keeps_legacy_keys(self):
        extra=[{'case_id':m+'-ssd-'+str(i),'model':m,'batch':3} for m in ['M1','M3','M4','M5','M6'] for i in range(4)]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'ssd.json';p.write_text(json.dumps({'cases':extra}))
            self.amend['additional_manifests']=[{'file':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}]
            merged=add_manifests(self.manifest,self.amend)
            self.amend['active_case_ids']=self.active+[c['case_id'] for c in extra]
            self.amend['priority_case_ids']=list(self.amend['active_case_ids'])
            selected=selected_cases(merged,'formal_active',self.amend)
            self.assertEqual(len(selected),60);self.assertEqual([c['case_id'] for c in selected[:40]],self.active)
            self.assertEqual(case_phase(extra[0],'formal_active'),'ssd20')
            self.assertEqual(case_phase(self.cases[0],'formal_active'),'formal32')
            p.write_text('{}')
            with self.assertRaises(ValueError):add_manifests(self.manifest,self.amend)
    def test_local_ownership_is_separate_and_preserves_case_identity(self):
        c=self.cases[-1];state={'entries':{}};amend={'execution_hosts':{c['case_id']:'local_wsl'}}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.assertTrue(sync_external(root,{'cases':[c]},amend,state))
            entry=state['entries']['followup16:'+c['case_id']]
            self.assertEqual(entry['state'],'assigned_local');self.assertNotIn('pid',entry)
            (root/'external_heartbeat.json').write_text(json.dumps({'cases':{c['case_id']:{'state':'running','pid':123,'updated_utc':'now','progress':{'steps':7}}}}))
            self.assertTrue(sync_external(root,{'cases':[c]},amend,state))
            self.assertEqual(entry['state'],'running_external');self.assertEqual(entry['external_progress']['steps'],7)
            self.assertEqual(entry['executor_pid'],123);self.assertNotIn('pid',entry)
        self.assertEqual(initial_reservation_bytes({'initial_reservation_gib':12}),12*(1<<30))
        self.assertGreater(2*initial_reservation_bytes({'initial_reservation_gib':12}),16*(1<<30))
    def test_physical_cpu_pools_are_disjoint_and_release_finished_capacity(self):
        manifest={'cases':[{'case_id':'m1','model':'M1'},{'case_id':'m3','model':'M3'},{'case_id':'m5','model':'M5'}]}
        state={'entries':{str(i):{'case_id':cid,'state':'running','pid':i+10} for i,cid in enumerate(['m1','m3','m5'])}}
        policy={'priority_models':['M1','M3'],'max_priority_physical_cores':2,'physical_core_groups':[[0,3],[1,4],[2,5]]}
        plan=priority_cpu_plan(manifest,state,policy)
        self.assertEqual(plan[10],{0,1,3,4});self.assertEqual(plan[11],{0,1,3,4});self.assertEqual(plan[12],{2,5})
        self.assertFalse(plan[10]&plan[12])
        state['entries']['0']['state']='reviewed';state['entries']['1']['state']='reviewed'
        self.assertEqual(priority_cpu_plan(manifest,state,policy),{12:{0,1,2,3,4,5}})
    def test_version_replacement_keeps_original_evidence_outside_active_scope(self):
        old=self.cases[0];replacement=dict(old,case_id=old['case_id']+'-cpu-native-v1')
        manifest=dict(self.manifest,cases=self.cases+[replacement])
        active=[x for x in self.active if x!=old['case_id']]+[replacement['case_id']]
        amended={**self.amend,'excluded_case_ids':[old['case_id']],'active_case_ids':active,'priority_case_ids':active}
        selected=selected_cases(manifest,'formal_active',amended)
        self.assertEqual(len(selected),40);self.assertNotIn(old['case_id'],{c['case_id'] for c in selected});self.assertIn(replacement,selected)
    def test_mature_reservation_never_reduces_an_unobserved_worker(self):
        state={'entries':{'x':{'state':'running','pid':999999999,'started_utc':'2026-01-01T00:00:00+00:00','output':'/nonexistent','initial_reservation_gib':3}}}
        self.assertFalse(mature_reservations(state,{'min_age_s':900}))
        self.assertEqual(state['entries']['x']['initial_reservation_gib'],3)
if __name__=='__main__':unittest.main()
