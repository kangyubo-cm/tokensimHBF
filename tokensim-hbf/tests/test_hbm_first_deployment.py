import unittest,os
from pathlib import Path
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import MemorySystemProfile
from TokenSim.hardware.hybrid_moe_memory import HybridMoeMemorySystem
from TokenSim.hardware.sparse_moe_memory import SparseMoeMemorySystem
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.latency import build_latency_backend
from TokenSim.moe.placement import build_expert_placement
from TokenSim.llm.llm_request import Request
ROOT=Path(__file__).resolve().parents[1]
class HBMFirstDeploymentTest(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.ctx=HardwareContext.load(ROOT/'data')
 def make(self,name,arch,tp):
  m=self.ctx.model(name);p=MemorySystemProfile.from_file(ROOT/f'data/memory_systems/hbf_arch_v1/{arch}');d=self.ctx.device(p.device_id)
  cls=SparseMoeMemorySystem if m.sparse_attention else HybridMoeMemorySystem
  s=cls(p,m,d,tensor_parallel_size=tp,tp_rank=0)
  pc=ParallelConfig(tensor_parallel_size=tp)
  b=build_latency_backend('analytical',device=d,model=m,parallel_config=pc,expert_placement=build_expert_placement(m.moe,pc,total_layers=m.num_layers))
  return m,p,s,b
 def test_full_M2_and_sparse_M5_weights_fit_HBM(self):
  for name,tp in [('qwen3.5-397b-a17b-fp8',8),('deepseek-v4-flash-fp4',4)]:
   for arch in ['a1_b200_hbm_cm7v_ssd_v1.json','a3_b200_h3_hbm_hbf_v1.json']:
    m,p,s,b=self.make(name,arch,tp);self.assertTrue(s.pin_model_weights_in_hbm);self.assertTrue(s.pin_embedding_in_hbm)
    self.assertEqual(s.hbm_weight_deployment['spilled_rank_weight_bytes'],0)
    self.assertEqual(sum(c.capacity_bytes for c in s.caches)+sum(s.pinned_model_bytes_per_stack),p.stacks*(s.near_bytes_per_stack-(p.staging_reserved_bytes_per_stack if p.mode=='hbm_ssd' else 0)))
 def test_partial_K3_static_residency_uses_HBM_capacity(self):
  m,p,s,b=self.make('kimi-k3-full-text','a1_b200_hbm_cm7v_ssd_v1.json',8);plan=s.hbm_weight_deployment
  self.assertFalse(s.pin_model_weights_in_hbm);self.assertTrue(s.pin_embedding_in_hbm)
  self.assertGreater(plan['pinned_rank_weight_bytes'],170*2**30);self.assertGreater(plan['spilled_rank_weight_bytes'],0)
  self.assertEqual(plan['pinned_rank_weight_bytes']+plan['spilled_rank_weight_bytes'],plan['active_rank_weight_bytes'])
  for i in range(p.stacks):self.assertLessEqual(s.pinned_model_bytes_per_stack[i]+plan['reserved_peak_workspace_bytes_per_stack']+p.weight_tile_bytes,s.near_bytes_per_stack)
  self.assertFalse(s._weight_is_hbm_pinned(0,('kv_cache',1,3,0)))
 def test_sparse_M5_runtime_never_fetches_static_model_from_backing(self):
  m,p,s,b=self.make('deepseek-v4-flash-fp4','a1_b200_hbm_cm7v_ssd_v1.json',4)
  q=Request(0,16,1,block_size=16);q.scheduled_tokens=16;base=b.estimate_step_latency([q]);s.process_step([q],0,base,lm_head_latency_s=b.last_step['lm_head_budget_us']*1e-6,expert_ids_by_layer=b.moe_expert_ids_by_layer,layer_phase_budget_us=b.last_step['layer_phase_budget_us'],step_overhead_budget_us=b.last_step['step_overhead_budget_us'])
  self.assertGreater(s.stats['logical_weight_read_bytes'],0);self.assertGreater(s.stats['pinned_weight_read_bytes'],0)
  self.assertGreater(s.stats['logical_hash_table_read_bytes'],0)
  self.assertEqual(s.stats['h2f_read_bytes'],0);self.assertEqual(s.stats['physical_page_read_bytes'],0)
  self.assertFalse(any(k[0]=='hash_table' for c in s.caches for k in c.entries))
if __name__=='__main__':unittest.main()
