import unittest
from pathlib import Path
from TokenSim.hardware import HardwareContext
from TokenSim.config.layers import FULL, LINEAR
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.hardware.campaign_memory import MemorySystemProfile
from TokenSim.hardware.hybrid_moe_memory import HybridMoeMemorySystem
from TokenSim.latency import build_latency_backend
from TokenSim.moe.placement import build_expert_placement
from TokenSim.llm.llm_request import Request
ROOT=Path(__file__).resolve().parents[1]
class K3FullAdapterTest(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.ctx=HardwareContext.load(ROOT/'data');cls.model=cls.ctx.model('kimi-k3-full-text')
  cls.profile=MemorySystemProfile.from_file(ROOT/'data/memory_systems/hbf_arch_v1/a1_b200_hbm_cm7v_ssd_v1.json');cls.device=cls.ctx.device(cls.profile.device_id)
 def backend(self):
  p=ParallelConfig(tensor_parallel_size=8)
  return build_latency_backend('analytical',device=self.device,model=self.model,parallel_config=p,expert_placement=build_expert_placement(self.model.moe,p,total_layers=93))
 def memory(self):return HybridMoeMemorySystem(self.profile,self.model,self.device,tensor_parallel_size=8,tp_rank=0)
 def test_full_checkpoint_exact_storage(self):
  self.assertEqual(sum(c.global_stored_bytes for c in self.model.weight_components),1560860324864)
  self.assertEqual(self.model.mixer_counts(),{LINEAR:69,FULL:24});self.assertEqual(self.model.moe.num_experts,896);self.assertEqual(self.model.moe.num_experts_per_tok,16)
  self.assertEqual(self.model.expert_params(),3*3584*3072);self.assertTrue(all(c.access_pattern!='unclassified' for c in self.model.weight_components))
 def test_nope_cache_keeps_unrotated_key_channel(self):
  self.assertTrue(self.model.mla_nope);self.assertEqual(self.model.kv_cache_head_dim,576);self.assertEqual(24*self.model.kv_cache_head_dim*2,27648)
 def test_full_rank_gate_state_and_chunk_prefill(self):
  s=self.model.linear_attention;self.assertTrue(s.full_rank_output_gate);self.assertEqual(s.low_rank_gate_gemms(8),[(1536,128)]);self.assertEqual(s.chunk_size,64)
  self.assertEqual(s.state_bytes(8),12*128*128*4+3*12*128*4*2)
 def test_projection_and_latent_shapes(self):
  b=self.backend();calls=[];b._gemm=lambda m,n,k,**kw:(calls.append((m,n,k)) or 1.0);b._elementwise=lambda *a:0.0
  ops=[];b._elementwise=lambda op,*a:(ops.append(op) or 0.0)
  b._attention_projections(2);self.assertIn((2,1536,7168),calls);self.assertNotIn("rope",ops);self.assertIn("sigmoid",ops)
  calls.clear();b._router_extra_us(2);b._latent_post_us(2);self.assertEqual(calls,[(2,3584,7168),(2,7168,448)])
 def test_embedding_pin_finite_capacity(self):
  s=self.memory();self.assertFalse(s.pin_model_weights_in_hbm);self.assertTrue(s.pin_embedding_in_hbm)
  expected=sum(round(c.rank_stored_bytes(8,1)) for c in self.model.weight_components if c.access_pattern=='token_embedding')
  self.assertGreater(sum(s.pinned_model_bytes_per_stack),170*2**30)
  self.assertEqual(sum(c.capacity_bytes for c in s.caches)+sum(s.pinned_model_bytes_per_stack),s.profile.stacks*(s.near_bytes_per_stack-s.profile.staging_reserved_bytes_per_stack))
 def test_latency_conservation_and_memory_bytes(self):
  b=self.backend();q=Request(0,1,1,block_size=16);q.scheduled_tokens=1;base=b.estimate_step_latency([q]);phases=b.last_step['layer_phase_budget_us']
  allphase=sum(sum(v for k,v in x.items() if k.endswith('_us') and k!='mixer_compute_us') for x in phases)
  self.assertAlmostEqual((allphase+b.last_step['lm_head_budget_us']+b.last_step['step_overhead_budget_us'])*1e-6,base)
  self.assertEqual(phases[0]['attn_res_pre_us'],0);self.assertGreater(phases[0]['attn_res_post_us'],0);self.assertGreater(phases[1]['ffn_latent_post_us'],0)
  s=self.memory();s.process_step([q],0,base,lm_head_latency_s=b.last_step['lm_head_budget_us']*1e-6,expert_ids_by_layer=b.moe_expert_ids_by_layer,layer_phase_budget_us=phases,step_overhead_budget_us=b.last_step['step_overhead_budget_us'])
  self.assertGreater(s.stats['physical_page_read_bytes'],0);self.assertEqual(s.stats['logical_kv_write_bytes'],27648);self.assertEqual(s.stats['logical_state_write_bytes'],69*12*128*128*4)
  self.assertEqual(s.stats['pinned_embedding_read_bytes'],s.stats['logical_embedding_read_bytes']);self.assertTrue(all(c.occupancy_bytes<=c.capacity_bytes for c in s.caches))
if __name__=='__main__':unittest.main()
