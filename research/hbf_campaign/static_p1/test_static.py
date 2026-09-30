import unittest,sys,os,tempfile,json
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'tokensim-hbf'/'tests'))
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'tokensim-hbf'))
from test_memory_fabric import _fabric
from .writer import CompactWriter
class StaticTests(unittest.TestCase):
    def test_queue0_direction_barrier_preserves_bytes(self):
        with patch.dict(os.environ,{'TOKENSIM_STATIC_QUEUE0':'1','TOKENSIM_EFFECT_CACHE_ENTRIES':'2'}):
            fabric=_fabric(2);fabric.enable_lazy()
        reads=fabric.transfer_many([(0,'read',8<<20,0.0),(1,'read',8<<20,0.0)],aggregate=True)
        end=max(x.completion_s for x in reads)
        write=fabric.transfer_many([(0,'write',4<<20,0.0)],aggregate=True)[0]
        self.assertGreaterEqual(write.completion_s,end+75e-6)
        self.assertEqual(sum(x.physical_media_bytes for x in reads),16<<20)
        self.assertEqual(write.physical_media_bytes,4<<20)
        self.assertGreater(fabric.static_queue0_barrier_wait_s,0)
        for size in [1<<20,2<<20,3<<20]:fabric.transfer_many([(0,'read',size,fabric._horizon)],aggregate=True)
        self.assertLessEqual(len(fabric._effects),2)
    def test_queue0_mixed_batch_is_sequential(self):
        with patch.dict(os.environ,{'TOKENSIM_STATIC_QUEUE0':'1'}):fabric=_fabric(1)
        items=fabric.transfer_many([(0,'read',4096,0.0),(0,'write',4096,0.0)],aggregate=False)
        self.assertGreaterEqual(items[1].reservations[0].start_s,items[0].completion_s)
    def test_compact_window_duration_and_independent_replicas(self):
        with tempfile.TemporaryDirectory() as d:
            w=CompactWriter(d)
            def emit(kind,t,replica,p):w({'event_type':kind,'sim_time_s':t,'replica_id':replica,'rank_id':replica,'payload':p})
            emit('step',1,0,{'latency':2,'running':3,'produced_output_tokens':3})
            emit('step',21,1,{'latency':1,'running':1})
            emit('step',2,0,{'latency':1,'running':2})
            emit('resource',2,0,{'resource_kind':'gc','tensor_class':'state','service_busy_s':None})
            result=w.close();rows=[json.loads(x) for x in Path(d,'dynamic_batch_windows.jsonl').read_text().splitlines()]
            a=next(x for x in rows if x['replica_id']==0)
            self.assertEqual(a['service_s'],3);self.assertEqual(a['batch_time_integral'],8)
            self.assertIsNone(json.loads(Path(d,'memory_link_windows.jsonl').read_text())['service_busy_s'])
if __name__=='__main__':unittest.main()
