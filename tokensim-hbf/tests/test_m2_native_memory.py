"""M2 keeps its original TP8 geometry and exact detailed memory semantics."""
import os,unittest
from unittest.mock import patch
from tests.test_cpu_kernels import NativeCPUEquivalence,ROOT
from TokenSim.hardware.campaign_memory import MemorySystemProfile
from TokenSim.hardware.hybrid_moe_memory import HybridMoeMemorySystem
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.latency import build_latency_backend
from TokenSim.llm.llm_request import Request
class M2NativeMemory(NativeCPUEquivalence):
 def test_original_m2_a1_a3_prefill_decode_bytes_and_finite_cache(self):
  model=self.ctx.model("qwen3.5-397b-a17b-fp8")
  for arch,filename in [("A1","a1_b200_hbm_cm7v_ssd_v1.json"),("A3","a3_b200_h3_hbm_hbf_v1.json")]:
   profile=MemorySystemProfile.from_file(ROOT/"data/memory_systems/hbf_arch_v1"/filename)
   device=self.ctx.device(profile.device_id);systems=[]
   for flag in ["0","1"]:
    with patch.dict(os.environ,{"TOKENSIM_CPU_LAYOUTS":flag,"TOKENSIM_CPU_KERNELS":flag,
       "TOKENSIM_PRIMARY_REF_CACHE":flag,"TOKENSIM_STATIC_QUEUE0":"1",
       "TOKENSIM_LAZY_FABRIC":"1","TOKENSIM_PERIODIC_UNITS":"1"}):
     systems.append(HybridMoeMemorySystem(profile,model,device,tensor_parallel_size=8,tp_rank=0))
   backend=build_latency_backend("analytical",device=device,model=model,
       parallel_config=ParallelConfig(tensor_parallel_size=8,data_parallel_size=1))
   request=Request(9,32,2,block_size=16);cursors=[0.0,0.0]
   for start,tokens in [(0,32),(32,1)]:
    request.num_computed_tokens=start;request.scheduled_tokens=tokens
    request.generation_idx=int(start>0)
    baseline=backend.estimate_step_latency([request])
    results=[]
    for i,m in enumerate(systems):
     row=m.process_step([request],cursors[i],baseline,
       lm_head_latency_s=backend.last_step["components_us"]["lm_head"]*1e-6,
       expert_ids_by_layer=backend.moe_expert_ids_by_layer,
       layer_phase_budget_us=backend.last_step["layer_phase_budget_us"],
       step_overhead_budget_us=backend.last_step["step_overhead_budget_us"])
     results.append(row);cursors[i] += baseline + row["exposed_stall_s"]
    self.compare(results[0],results[1]);self.compare(self.state(systems[0]),self.state(systems[1]))
   for key in ["logical_state_write_bytes","logical_kv_write_bytes","logical_expert_weight_read_bytes"]:
    self.assertGreater(systems[1].stats[key],0)
   self.assertTrue(all(c.occupancy_bytes<=c.capacity_bytes for c in systems[1].caches))
if __name__=="__main__":
 r=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite([M2NativeMemory("test_original_m2_a1_a3_prefill_decode_bytes_and_finite_cache")]))
 raise SystemExit(not r.wasSuccessful())
