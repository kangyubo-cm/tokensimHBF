from pathlib import Path
import sys,json,time,hashlib
r=Path('/home/kyb/HBFidea/manager/code/tokensim-hbf');sys.path.insert(0,str(r))
import simpy
from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.hardware import HardwareContext
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request
ctx=HardwareContext.load(r/'data');data=[];timing={}
for mid,model,arch,tp,dp in [('m6','deepseek-v4.1-flash-fp4','a2',8,1),('m6','deepseek-v4.1-flash-fp4','a3',8,1),('m5','deepseek-v4-flash-fp4','a3',4,2)]:
 name=f'{mid}_{arch}';cluster_file=r/f'data/clusters/hbf_arch_v1/{mid}_{arch}_b200_tp{tp}{"_dp2" if dp==2 else ""}.json'
 cluster=ClusterConfig.from_file(cluster_file);psla=PSLAConfig.from_file(r/f'data/psla/hbf_arch_v1/{model}.json')
 e=LLMEngine(env=simpy.Environment(),block_size=16,batching='paged-attn',kv_transfer_config=cluster.effective_kv_transfer(),psla_config=psla,cluster_config=cluster,hardware=ctx,parallel_config=cluster.parallel_config,prefill_worker_pool_type='round_robin',decode_worker_pool_type='round_robin',max_parallem_sum=256,latency_backend_type='analytical',prefix_cache_enabled=False,dp_affinity_policy='stable_hash',memory_system_profile_path=str(r/f'data/memory_systems/hbf_arch_v1/{"a2_b200_hbf_sram_v1.json" if arch=="a2" else "a3_b200_h3_hbm_hbf_v1.json"}'))
 w=e.workers[0];req=Request(0,8,2,block_size=16);rows=[];now=0.;start=time.perf_counter()
 for step in range(2):
  req.scheduled_tokens=8 if step==0 else 1
  if step: req.num_computed_tokens=8;req.generation_idx=1
  e.env._now=now
  latency=w.dynamic_batch([req]);now+=latency
  rows.append({'latency':latency,'resources':[peer._pending_resource_events for peer in e.memory_peers(w)],'snapshot':[peer.memory_system.snapshot() for peer in e.memory_peers(w)]})
 timing[name]=time.perf_counter()-start;data.append({'case':name,'rows':rows})
raw=json.dumps(data,sort_keys=True,separators=(',',':')).encode();out=p=Path(__file__).parent
(out/f'{sys.argv[1]}_science.json').write_bytes(raw)
result={'science_sha256':hashlib.sha256(raw).hexdigest(),'timing_s':timing};(out/f'{sys.argv[1]}_summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
