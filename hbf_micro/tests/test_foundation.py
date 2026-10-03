import math
import unittest
from dataclasses import replace
from hbf_micro.geometry import Geometry,PageAddress,BlockAddress
from hbf_micro.interfaces import MemoryOp,Operation,HandoffBundle,StateRef
from hbf_micro.media import MediaEngine,MediaTiming,MediaCommand,MediaOperation,DeviceConfig,PathHop
from hbf_micro.simulator import HBFMicroSimulator
from hbf_micro.mapping import CapacityError
from hbf_micro.primitives import (PrimitiveShape,recurrent_prefill,recurrent_decode,mla_prefill,
    qsa_prefill,qsa_decode,qsa_decode_reads,qsa_prefill_with_reads,layer_boundary,handoff_fence,expert_traffic)

P=4096
R=4e-6
W=75e-6
E=1e-3  # explicit test assumption, NOT a sourced HBF erase latency

def geo(planes=1,blocks=4,pages=4,dies=1,stacks=1):
    return Geometry(stacks,dies,planes,blocks,pages,P)

def cfg(g=None,**kw):
    return DeviceConfig(g or geo(),MediaTiming(R,W,E,latch_copy_s=0.0),**kw)

def read(cid,addr,t=0,deps=()):
    return MediaCommand(cid,MediaOperation.READ,addr,t,deps,logical_bytes=P)

def write(cid,addr,t=0,deps=()):
    return MediaCommand(cid,MediaOperation.PROGRAM,addr,t,deps,logical_bytes=P)

def op(cid,action,obj='x',offset=0,size=P,t=0,deps=(),version=None):
    return MemoryOp(t,'r','decode',0,'gdn','recurrent_state',action,obj,offset,size,'fp32',0,cid,deps,version)

class PhysicalTests(unittest.TestCase):
    def test_geometry_units_and_address_bounds(self):
        g=geo(planes=2,dies=2,stacks=2)
        self.assertEqual(g.capacity_bytes,2*2*2*4*4*P)
        with self.assertRaises(ValueError):g.validate(PageAddress(0,2,0,0,0))
        with self.assertRaises(TypeError):g.pages_in(PageAddress(0,0,0,0,0))

    def test_single_plane_n_reads_equal_n_tR(self):
        addresses=[PageAddress(0,0,0,i//4,i%4) for i in range(7)]
        e=MediaEngine(cfg()).run([read(str(i),a) for i,a in enumerate(addresses)],preloaded=addresses)
        self.assertAlmostEqual(e.loop.now,7*R,places=12)
        self.assertEqual(e.stats.foreground_physical_read_bytes,7*P)

    def test_distinct_planes_overlap_and_optional_die_gate(self):
        pages=[PageAddress(0,0,p,0,0) for p in range(2)]
        parallel=MediaEngine(cfg(geo(planes=2))).run([read(str(i),a) for i,a in enumerate(pages)],preloaded=pages)
        serial=MediaEngine(cfg(geo(planes=2),array_busy_domain='die')).run([read(str(i),a) for i,a in enumerate(pages)],preloaded=pages)
        self.assertAlmostEqual(parallel.loop.now,R,places=12)
        self.assertAlmostEqual(serial.loop.now,2*R,places=12)

    def test_program_nonpreemptively_blocks_plane_read(self):
        a=PageAddress(0,0,0,0,0)
        e=MediaEngine(cfg()).run([write('w',a),read('r',a,1e-6)])
        self.assertAlmostEqual(e.completed['r'],W+R,places=12)

    def test_cache_register_pipeline_and_finite_occupancy(self):
        pages=[PageAddress(0,0,0,0,i) for i in range(3)]
        path=(PathHop('phy',P/10e-6,0,role='phy'),)
        single=MediaEngine(cfg(read_path=path,cache_buffers_per_plane=0)).run([read(str(i),a) for i,a in enumerate(pages)],preloaded=pages)
        double=MediaEngine(cfg(read_path=path,cache_buffers_per_plane=1)).run([read(str(i),a) for i,a in enumerate(pages)],preloaded=pages)
        self.assertAlmostEqual(single.loop.now,42e-6,places=12)
        self.assertAlmostEqual(double.loop.now,34e-6,places=12)
        self.assertTrue(all(v['peak']<=v['capacity'] for v in double.resource_stats().values()))

    def test_pipeline_ablation_keeps_total_buffer_budget_fixed(self):
        pages=[PageAddress(0,0,0,0,i) for i in range(3)]
        base=cfg(read_path=(PathHop('phy',P/10e-6,0,role='phy'),),cache_buffers_per_plane=1)
        serial=MediaEngine(replace(base,read_cache_pipeline_enabled=False)).run([read(str(i),a) for i,a in enumerate(pages)],preloaded=pages)
        piped=MediaEngine(base).run([read(str(i),a) for i,a in enumerate(pages)],preloaded=pages)
        self.assertEqual({k:v['capacity'] for k,v in serial.resource_stats().items()}, {k:v['capacity'] for k,v in piped.resource_stats().items()})
        self.assertLess(piped.loop.now,serial.loop.now)

    def test_downstream_is_reserved_only_when_data_ready(self):
        a,b=PageAddress(0,0,0,0,0),PageAddress(0,0,1,0,0)
        path=(PathHop('gpu_link',P/10e-6,0,scope='global',role='package'),)
        e=MediaEngine(cfg(geo(planes=2),read_path=path)).run(
            [write('program',a),read('slow',a,1e-6),read('ready',b,2e-6)],preloaded=[b])
        self.assertLess(e.completed['ready'],e.completed['slow'])
        self.assertAlmostEqual(e.completed['ready'],20e-6,places=12)

    def test_erase_block_required_and_reprogram_after_erase(self):
        a=PageAddress(0,0,0,0,0)
        with self.assertRaises(TypeError):MediaEngine(cfg()).run([MediaCommand('bad',MediaOperation.ERASE,a)])
        with self.assertRaisesRegex(ValueError,'twice'):MediaEngine(cfg()).run([write('a',a),write('b',a,deps=('a',))])
        commands=[write('a',a),MediaCommand('e',MediaOperation.ERASE,a.block_address,depends_on=('a',)),write('b',a,deps=('e',))]
        e=MediaEngine(cfg()).run(commands)
        self.assertEqual(e.wear.erase_counts[a.block_address],1)
        self.assertEqual(e.stats.erase_bytes,4*P)

    def test_unknown_erase_is_not_zero_latency(self):
        c=replace(cfg(),timing=MediaTiming(R,W,None))
        with self.assertRaises(NotImplementedError):MediaEngine(c).run([MediaCommand('e',MediaOperation.ERASE,BlockAddress(0,0,0,0))])
        with self.assertRaises(ValueError):HBFMicroSimulator(c,gc_enabled=True)

    def test_unspecified_register_copy_is_not_free(self):
        a=PageAddress(0,0,0,0,0)
        unknown=replace(cfg(),timing=MediaTiming(R,W,E))
        with self.assertRaisesRegex(NotImplementedError,'copy latency'):
            MediaEngine(unknown).run([read('r',a)],preloaded=[a])

    def test_equal_peripheral_lane_budget_does_not_invent_speedup(self):
        g=geo(dies=2);pages=[PageAddress(0,d,0,0,0) for d in range(2)]
        a=MediaEngine(cfg(g,peripheral_organization='per_die',peripheral_lanes_per_scope=1)).run([read(str(i),p) for i,p in enumerate(pages)],preloaded=pages)
        b=MediaEngine(cfg(g,peripheral_organization='base_die',peripheral_lanes_per_scope=2)).run([read(str(i),p) for i,p in enumerate(pages)],preloaded=pages)
        self.assertAlmostEqual(a.loop.now,b.loop.now,places=12)

    def test_shared_package_link_caps_parallel_stacks(self):
        g=geo(stacks=2);pages=[PageAddress(s,0,0,0,0) for s in range(2)]
        c=cfg(g,read_path=(PathHop('gpu',P/10e-6,0,scope='global',role='package'),))
        e=MediaEngine(c).run([read(str(i),p) for i,p in enumerate(pages)],preloaded=pages)
        self.assertAlmostEqual(e.loop.now,R+20e-6,places=12)

class MappingTests(unittest.TestCase):
    def test_model_interface_rejects_physical_plane(self):
        with self.assertRaises(ValueError):replace(op('x',Operation.READ),metadata={'physical_plane':3})
        with self.assertRaises(TypeError):MemoryOp(**{**op('x',Operation.READ).to_dict(),'plane':1})

    def test_out_of_place_partial_update_charges_rmw(self):
        sim=HBFMicroSimulator(cfg(),gc_enabled=True);sim.preload('x',P)
        old=sim.store.logical[('x',0)]
        result=sim.run([op('w',Operation.WRITE,offset=64,size=64,version=1),op('r',Operation.READ,deps=('w',),version=1)])
        self.assertNotEqual(old,sim.store.logical[('x',0)])
        self.assertEqual(result.stats['rmw_read_bytes'],P)
        self.assertEqual(result.stats['host_write_bytes'],64)
        self.assertEqual(result.stats['write_granularity_amplification'],64)
        self.assertEqual(result.stats['total_waf'],64)

    def test_blocking_gc_copies_valid_pages_and_conserves_writes_wear(self):
        sim=HBFMicroSimulator(cfg(geo(blocks=2)),gc_enabled=True);sim.preload('x',4*P)
        result=sim.run([op('w0',Operation.WRITE,version=1),op('w1',Operation.WRITE,offset=P,version=2),op('all',Operation.READ,size=4*P,deps=('w0','w1'),version=2)])
        st=result.stats
        self.assertEqual((st['gc_read_bytes'],st['gc_program_bytes'],st['erase_operations']),(3*P,3*P,1))
        self.assertEqual(st['physical_program_bytes'],5*P)
        self.assertEqual(st['total_waf'],2.5)
        self.assertEqual(st['free_pages']+st['valid_pages']+st['invalid_pages'],8)
        self.assertEqual(st['initial_programmed_pages']+st['physical_program_bytes']//P-st['erase_bytes']//P,st['valid_pages']+st['invalid_pages'])
        self.assertEqual(result.wear['histogram_including_unworn_blocks'],{0:1,1:1})

    def test_gc_copy_does_not_use_gpu_package_link(self):
        path=(PathHop('tsv',1e9,0,role='internal'),PathHop('base',1e9,0,role='base'),PathHop('gpu',1e9,0,scope='global',role='package'))
        sim=HBFMicroSimulator(cfg(geo(blocks=2),read_path=path),gc_enabled=True);sim.preload('x',4*P)
        result=sim.run([op('a',Operation.WRITE,version=1),op('b',Operation.WRITE,offset=P,version=2)])
        gc_ids={c.command_id for c in sim.commands if c.cause=='gc'}
        self.assertFalse(any(e['resource'].startswith('gpu/') and e['command_id'] in gc_ids for e in result.events))

    def test_subpage_rmw_keeps_logical_external_bytes_and_physical_internal_bytes(self):
        path=(PathHop('tsv',1e9,0,role='internal'),PathHop('base',1e9,0,role='base'),PathHop('gpu',1e9,0,scope='global',role='package'))
        sim=HBFMicroSimulator(cfg(read_path=path));sim.preload('x',P)
        result=sim.run([op('w',Operation.WRITE,offset=64,size=64,version=1)])
        self.assertEqual(result.stats['path_bytes']['gpu/global'],64)
        self.assertEqual(result.stats['path_bytes']['tsv/s0'],2*P)
        self.assertEqual(result.stats['physical_program_bytes'],P)
        self.assertEqual(result.resource_stats['base/copy_merge_buffer']['peak'],1)

    def test_discard_invalidates_without_erasing(self):
        sim=HBFMicroSimulator(cfg());sim.preload('x',P)
        result=sim.run([op('drop',Operation.DISCARD,size=0)])
        self.assertEqual(result.stats['invalid_pages'],1)
        self.assertEqual(result.stats['erase_operations'],0)
        self.assertIsNone(result.stats['gc_waf'])
        self.assertIsNone(result.stats['gc_program_bytes'])

    def test_experts_and_state_interfere_on_shared_plane(self):
        sim=HBFMicroSimulator(cfg());sim.preload('expert',P);sim.preload('state',P)
        state=op('state-update',Operation.WRITE,obj='state',version=1)
        expert=replace(op('expert-read',Operation.READ,obj='expert',t=1e-6),object_type='expert_weight')
        result=sim.run([state,expert])
        self.assertGreaterEqual(result.operations[1].completed_at_s,W+R)
        self.assertEqual(result.traffic_by_object_type['expert_weight']['physical_reads'],1)

    def test_mapping_changes_read_waves_without_model_physical_addresses(self):
        g=geo(planes=2);vals=[]
        for policy in ['naive_object_local','plane_striped']:
            sim=HBFMicroSimulator(cfg(g),mapping=policy);sim.preload('weights',8*P)
            result=sim.run([op('load',Operation.READ,obj='weights',size=8*P)])
            vals.append(result.layout_read_wave_amplification['load'])
        self.assertEqual(vals,[2.0,1.0])

    def test_read_wave_group_spans_multiple_semantic_operations(self):
        sim=HBFMicroSimulator(cfg(geo(planes=2)));sim.preload('weights',8*P)
        ops=[replace(op(f'read{i}',Operation.READ,obj='weights',offset=i*P),access_group_id='tile0') for i in range(8)]
        result=sim.run(ops)
        self.assertEqual(result.layout_read_wave_amplification['group:tile0'],2.0)
        self.assertEqual(len(result.layout_read_wave_amplification),1)

    def test_dependency_latency_and_missing_initialization(self):
        sim=HBFMicroSimulator(cfg());result=sim.run([op('w',Operation.WRITE,version=1),op('r',Operation.READ,deps=('w',),version=1)])
        self.assertAlmostEqual(result.operations[1].dependency_wait_s,W,places=12)
        self.assertAlmostEqual(result.operations[1].response_time_s,R,places=12)
        self.assertIsNone(result.operations[1].exposed_gpu_stall_s)
        with self.assertRaises(ValueError):HBFMicroSimulator(cfg()).run([op('bad',Operation.READ)])

    def test_immutable_snapshot_and_stale_version(self):
        with self.assertRaises(ValueError):HBFMicroSimulator(cfg()).run([replace(op('a',Operation.WRITE,version=1),metadata={'immutable':True}),op('b',Operation.WRITE,version=2)])
        sim=HBFMicroSimulator(cfg());sim.preload('x',P,version=3)
        with self.assertRaises(ValueError):sim.run([op('bad',Operation.READ,version=2)])

class PrimitiveTests(unittest.TestCase):
    def setUp(self):self.s=PrimitiveShape(8,2,4,4,3,2,4,8,128,256)

    def test_recurrent_prefill_final_state_not_token_kv(self):
        for kind in ['kda','gdn']:
            a=recurrent_prefill(self.s,tokens=4,kind=kind)
            b=recurrent_prefill(self.s,tokens=40,kind=kind)
            get=lambda t:sum(x.size for x in t.operations if x.operation==Operation.WRITE and x.object_type=='recurrent_state')
            self.assertEqual(get(a),get(b));self.assertEqual(get(a),self.s.state_bytes)
            self.assertFalse(any(x.object_type=='kv_cache' for x in b.operations))

    def test_decode_state_read_write_and_conv_persist(self):
        t=recurrent_decode(self.s,boundary=16)
        self.assertEqual(sum(x.size for x in t.operations if x.operation==Operation.READ),self.s.state_bytes+self.s.conv_bytes)
        self.assertEqual(sum(x.size for x in t.operations if x.operation==Operation.WRITE),self.s.state_bytes+self.s.conv_bytes)

    def test_kimi_mla_nope_does_not_invent_rope_cache(self):
        t=mla_prefill(self.s,tokens=7)
        self.assertEqual(t.operations[0].size,7*self.s.latent_dim*self.s.kv_element_bytes)
        self.assertEqual(t.operations[0].metadata['position_encoding'],'NoPE')

    def test_qsa_compresses_indexer_not_core_kv_and_tail_is_mandatory(self):
        t=qsa_prefill(self.s,tokens=9)
        sizes={x.object_type:x.size for x in t.operations}
        self.assertEqual(sizes['kv_cache'],9*self.s.qsa_kv_bytes_per_token)
        self.assertEqual(sizes['indexer_cache'],2*self.s.index_dim*self.s.index_element_bytes)
        reads=qsa_decode_reads(self.s,context_tokens=9,selected_blocks=(0,))
        self.assertEqual(sum(x.size for x in reads.operations if x.object_type=='kv_cache'),5*self.s.qsa_kv_bytes_per_token)
        with self.assertRaises(ValueError):qsa_decode_reads(self.s,context_tokens=9,selected_blocks=(2,))

    def test_qsa_complete_block_update_flushes_tail(self):
        t=qsa_decode(self.s,boundary=3,selected_blocks=(0,))
        writes=[x for x in t.operations if x.operation==Operation.WRITE]
        self.assertEqual(sum(x.size for x in writes if x.object_type=='kv_cache'),self.s.qsa_kv_bytes_per_token)
        self.assertEqual(sum(x.size for x in writes if x.object_type=='indexer_cache'),self.s.index_dim*self.s.index_element_bytes)
        self.assertTrue(any(x.operation==Operation.DISCARD for x in t.operations))
        sim=HBFMicroSimulator(cfg(geo(blocks=8)))
        for obj,size in t.initial_objects.items():sim.preload(obj,size,t.initial_versions[obj])
        result=sim.run(t.operations)
        self.assertTrue(all(x.status=='completed' for x in result.operations))

    def test_handoff_requires_every_group_at_one_boundary(self):
        a=recurrent_prefill(self.s,tokens=8);b=mla_prefill(self.s,tokens=8)
        refs=tuple(a.state_refs+b.state_refs)
        bundle=HandoffBundle('r0',8,refs,('recurrent_state','convolution_state','latent_cache'),tuple(x.object_id for x in refs))
        fence=handoff_fence(bundle);self.assertEqual(len(fence.depends_on),3)
        with self.assertRaises(ValueError):replace(bundle,objects=refs[:-1]).validate()
        with self.assertRaises(ValueError):replace(bundle,objects=(replace(refs[0],token_boundary=7),*refs[1:])).validate()

    def test_prefill_bundle_can_feed_decode_without_fabricated_kv(self):
        prefill=recurrent_prefill(self.s,tokens=8)
        mla=mla_prefill(self.s,tokens=8)
        refs=tuple(prefill.state_refs+mla.state_refs)
        fence=handoff_fence(HandoffBundle('r0',8,refs,('recurrent_state','convolution_state','latent_cache'),tuple(r.object_id for r in refs)))
        decode=recurrent_decode(self.s,boundary=8,handoff_dependency=fence.op_id)
        sim=HBFMicroSimulator(cfg(geo(blocks=8)))
        for obj,size in prefill.initial_objects.items():sim.preload(obj,size)
        result=sim.run(prefill.operations+mla.operations+[fence]+decode.operations)
        by_id={r.op_id:r for r in result.operations}
        for operation in decode.operations:
            self.assertGreaterEqual(by_id[operation.op_id].eligible_at_s,by_id[fence.op_id].completed_at_s)
        self.assertEqual(sim.store.versions['r/r0/L0/state'],9)

    def test_layer_boundary_is_activation_not_state_to_kv_conversion(self):
        for src,dst in [('kda','gated_mla_nope'),('qsa','gdn')]:
            ops=layer_boundary(request_id='r',producer_layer=0,producer_type=src,consumer_layer=1,consumer_type=dst,activation_bytes=64,producer_done='producer')
            self.assertEqual({x.object_type for x in ops},{'activation'})

    def test_boundary_can_alias_producer_output_without_duplicate_write(self):
        trace=recurrent_prefill(self.s,tokens=8)
        output=trace.operations[-1]
        boundary=layer_boundary(request_id='r0',producer_layer=0,producer_type='kda',consumer_layer=1,consumer_type='mla',activation_bytes=output.size,producer_done=output.op_id,producer_output=output)
        self.assertEqual(len(boundary),1)
        self.assertEqual(boundary[0].logical_object_id,output.logical_object_id)
        self.assertEqual(boundary[0].operation,Operation.READ)

    def test_moe_identifies_logical_experts_without_planes(self):
        ops=expert_traffic(request_id='r',layer_id=3,selected_experts=(2,7),bytes_per_expert=1234)
        self.assertEqual(sum(x.size for x in ops),2468)
        self.assertTrue(all(x.object_type=='expert_weight' for x in ops))
        self.assertFalse(any('plane' in x.to_dict() for x in ops))

if __name__=='__main__':unittest.main()
