import unittest,tempfile,json,tarfile
from pathlib import Path
from .common import atomic,sha,read
from .import_external import main as receive
from .queue import postcheck
class ExternalTransferTests(unittest.TestCase):
    def test_archive_binding_and_independent_postcheck(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'source';source.mkdir();incoming=root/'external_incoming';incoming.mkdir()
            cid='fixture-local';case={'case_id':cid,'model':{'id':'M5'},'architecture':{'id':'A2'},'trace':{'id':'thinking','request_count':1,'input_tokens':16,'output_tokens':2},'configuration_sha256':'fixture','code':{'commit':'fixture-commit'}}
            sourcecase=root/'approved.json';atomic(sourcecase,case);atomic(source/'case.json',case)
            atomic(root/'manifest.json',{'cases':[{'case_id':cid,'file':str(sourcecase),'sha256':sha(sourcecase)}]})
            atomic(root/'queue_override.json',{'execution_hosts':{cid:'local_wsl'}})
            atomic(source/'summary.json',{'state':'succeeded','case_id':cid,'scope':'test_fixture','requests':1,'input_tokens':16,'output_tokens':2,'workers':[{}]*8,'worker_threads':1,'related_work_modules_loaded':[],'gc':{'latency':None},'virtual_duration_s':1.0,'wall_s':.1,'peak_rss_kib':1,'node_counter_sum':{},'policy':{}})
            (source/'requests.jsonl').write_text(json.dumps({'id':0,'status':'succeeded','requested_input_tokens':16,'requested_output_tokens':2,'produced_output_tokens':2,'ttft_s':.2,'tpot_s':.1,'e2e_s':.3})+'\n')
            archive=incoming/'fixture.tar.gz'
            with tarfile.open(archive,'w:gz') as tf:
                for p in source.iterdir():tf.add(p,arcname=p.name)
            with self.assertRaises(ValueError):receive(root,cid,str(archive),'incorrect')
            receive(root,cid,str(archive),sha(archive))
            out=root/'external_results'/cid
            self.assertEqual(read(out/'receipt.json')['source_case_sha256'],sha(sourcecase))
            result=postcheck({'output':str(out),'smoke':False})
            self.assertEqual(result['counts']['output_tokens'],2)
            self.assertEqual(result['postcheck'],'passed')
if __name__=='__main__':unittest.main()
