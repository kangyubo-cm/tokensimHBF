import unittest,tempfile,json,hashlib
from pathlib import Path
from .queue import selected_cases,case_phase,selected_entries,add_manifests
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
if __name__=='__main__':unittest.main()
