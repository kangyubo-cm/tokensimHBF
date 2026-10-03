import unittest,json,tempfile
from dataclasses import replace
from pathlib import Path
from hbf_micro.interfaces import Operation
from hbf_micro.policies import PolicyConfig,prepare_policy_trace
from hbf_micro.simulator import HBFMicroSimulator
from hbf_micro.sweep import case
from hbf_micro.models import load_model
from hbf_micro.service import ServiceTable,ServiceQuery,OutOfDomain
from hbf_micro.replay import replay_window
from hbf_micro.media import MediaEngine,MediaCommand,MediaOperation
from hbf_micro.geometry import PageAddress
from test_foundation import cfg,geo,op,P

class PolicyTests(unittest.TestCase):
    def test_independent_stack_copy_buffers_are_finite_and_overlap(self):
        commands=[];initial=[]
        for stack in range(2):
            src=PageAddress(stack,0,0,0,0);dst=PageAddress(stack,0,0,1,0);initial.append(src);copy=f'copy{stack}'
            commands += [MediaCommand(copy+'r',MediaOperation.READ,src,cause='gc',copy_id=copy),MediaCommand(copy+'w',MediaOperation.PROGRAM,dst,depends_on=(copy+'r',),cause='gc',copy_id=copy)]
        config=replace(cfg(geo(stacks=2)),gc_copy_buffer_scope='stack')
        parallel=MediaEngine(config).run(commands,preloaded=initial)
        serial=MediaEngine(replace(config,gc_copy_buffer_scope='global')).run(commands,preloaded=initial)
        self.assertAlmostEqual(serial.loop.now,2*parallel.loop.now)
        for name,stats in parallel.resource_stats().items():self.assertLessEqual(stats['peak'],stats['capacity'])

    def test_many_parent_fence_keeps_one_waiter_per_dependency(self):
        pages=[PageAddress(0,0,0,i//4,i%4) for i in range(128)]
        commands=[MediaCommand(str(i),MediaOperation.READ,a) for i,a in enumerate(pages)]
        commands.append(MediaCommand('fence',MediaOperation.FENCE,None,depends_on=tuple(str(i) for i in range(128))))
        engine=MediaEngine(cfg(geo(blocks=40))).run(commands,preloaded=pages)
        self.assertEqual(len(engine.completed),129)
        self.assertFalse(engine.waiters)
        self.assertLess(len(engine.events),600)

    def test_baselines_have_real_mapping_effect(self):
        values=[]
        for policy in ['naive','flashaccel_like','hbflex_like']:
            s=HBFMicroSimulator(cfg(geo(planes=2)),mapping=policy);s.preload('w',8*P)
            r=s.run([op('r',Operation.READ,obj='w',size=8*P)])
            values.append(r.layout_read_wave_amplification['r'])
        self.assertEqual(values,[2,1,1])

    def test_hbflex_combines_but_preserves_ingress_and_latest_version(self):
        raw=[op('w1',Operation.WRITE,size=64,version=1),op('w2',Operation.WRITE,size=64,version=2)]
        merged,aliases,st=prepare_policy_trace(raw,PolicyConfig('hbflex_like'),P)
        self.assertEqual(len(merged),1);self.assertEqual(st['peak_dirty_buffer_bytes'],P)
        s=HBFMicroSimulator(cfg(),mapping='hbflex_like');s.preload('x',P)
        r=s.run(merged)
        self.assertEqual(r.stats['host_write_bytes'],128)
        self.assertEqual(r.stats['physical_program_bytes'],P)
        self.assertEqual(s.store.versions['x'],2)
        self.assertEqual(aliases['w1'],'w2')

    def test_read_dependency_flushes_dirty_page(self):
        raw=[op('w',Operation.WRITE,version=1),op('r',Operation.READ,deps=('w',),version=1),op('w2',Operation.WRITE,version=2)]
        out,_,_=prepare_policy_trace(raw,PolicyConfig('hbflex_like'),P)
        self.assertEqual([x.op_id for x in out],['w','r','w2'])
        s=HBFMicroSimulator(cfg(),mapping='hbflex_like');s.preload('x',P);r=s.run(out)
        self.assertEqual(r.stats['host_write_bytes'],2*P)

    def test_all_policies_conserve_gc_and_wear(self):
        for policy in ['naive','flashaccel_like','hbflex_like']:
            s=HBFMicroSimulator(cfg(geo(blocks=2)),mapping=policy,gc_enabled=True);s.preload('x',4*P)
            r=s.run([op('a',Operation.WRITE,version=1),op('b',Operation.WRITE,offset=P,version=2)])
            self.assertEqual(r.stats['physical_program_bytes'],5*P)
            self.assertEqual(r.wear['maximum'],1)

    def test_program_read_interference_is_not_a_constant_multiplier(self):
        base=dict(policy='flashaccel_like',operation='read',size_pages=8,active_planes=4,load_skew=1,queue=2)
        a=case(dict(base,write_fraction=0));b=case(dict(base,write_fraction=1))
        self.assertGreater(b['latency_s'],a['latency_s'])

if __name__=='__main__':unittest.main()

class NativeModelTests(unittest.TestCase):
    def setUp(self):self.root=Path(__file__).resolve().parents[2]/'research/hbf_micro_v2'
    def test_qwen_grouped_conv_and_state_geometry(self):
        m=load_model(self.root/'sources','qwen38_flash_next');shape=m.shape()
        self.assertEqual(shape.state_heads,6);self.assertEqual(shape.state_key_heads,2)
        self.assertEqual(shape.conv_bytes,(2*2*128+6*128)*4*2)
        self.assertEqual(m.index_bytes_per_token,12*64)
    def test_kimi_nope_retains_unrotated_shared_key(self):
        m=load_model(self.root/'sources','kimi_k3')
        self.assertEqual(m.latent_dim,576);self.assertEqual(m.kv_bytes_per_token,24*576*2)
    def test_prefill_is_chunkwise_not_decode_state_io_times_tokens(self):
        m=load_model(self.root/'sources','kimi_k3')
        a=m.aggregate(64,0,0,0,1,2080,64,1)
        b=m.aggregate(0,64,64*64,64*64,0,0,0,64)
        self.assertEqual(a['state_write']*64,b['state_write'])
        self.assertGreater(a['chunkwise_prefill_flops'],0)
        self.assertEqual(a['decode_recurrence_flops'],0)
    def test_query_uses_table_not_micro_and_shares_immutable_rows(self):
        path=self.root/'tables/service_table.json'
        a,b=ServiceTable(path),ServiceTable(path)
        self.assertIs(a.lookup,b.lookup)
        q=ServiceQuery('read',P,4,1,0,0,'naive')
        self.assertEqual(a.query(q),a.query(q));self.assertEqual(a.stats()['detailed_replay_calls'],0)
        self.assertEqual(a.stats()['cache']['hits'],1)
        with self.assertRaises(OutOfDomain):a.query(replace(q,queue=999))
    def test_window_receipts_and_wave_stats(self):
        raw=[op('r',Operation.READ,size=4*P)]
        r=replay_window(cfg(geo(planes=2)),raw,{'x':4*P},policy='flashaccel_like')
        self.assertEqual(r['semantic_receipts'][0]['logical_read_bytes'],4*P)
        self.assertAlmostEqual(r['read_waves']['r']['occupied_bin_amplification'],1)

class FastGCTests(unittest.TestCase):
    def test_fast_gc_conserves_physical_bytes_and_does_not_fabricate_wear(self):
        from hbf_micro.gc_service import FastGC
        root=Path(__file__).resolve().parents[2]/'research/hbf_micro_v2'
        gc=FastGC(root/'tables/gc_service_curve.json',8*2**20,4*2**20,stacks=8,victim_live_fraction=.25)
        latency=gc.write(12*2**20,12*2**20);st=gc.stats()
        self.assertEqual(st['initial_occupied_bytes']+st['physical_program_bytes']-st['erase_bytes'],st['remaining_programmed_bytes'])
        self.assertGreaterEqual(st['free_erased_bytes'],0)
        self.assertGreater(st['gc_program_bytes'],0);self.assertGreater(latency,0)
        self.assertIsNone(st['per_block_wear'])
