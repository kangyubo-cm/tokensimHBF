import sys,json,time,hashlib,subprocess
from pathlib import Path
BASE=Path(sys.argv[1]);OUT=Path(sys.argv[2]);sys.path[:0]=[str(BASE),str(BASE/'tokensim-hbf')]
import simpy
from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.hardware import HardwareContext
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request
DATA=BASE/'tokensim-hbf/data'
ctx=HardwareContext.load(DATA)
def canonical(v):
 if isinstance(v,dict):return {str(k):canonical(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [canonical(x) for x in v]
 if hasattr(v,'tolist'):return v.tolist()
 if hasattr(v,'item'):return v.item()
 return v
result=[]
for mid,model,arch,tp,dp,batch in [('M1','qwen3.5-35b-a3b-fp8','a2',2,4,8),('M2','qwen3.5-397b-a17b-fp8','a2',8,1,8),('M2','qwen3.5-397b-a17b-fp8','a3',8,1,32)]:
 clusterfile=f'{mid.lower()}_{arch}_b200_tp{tp}'+(f'_dp{dp}' if dp>1 else '')+'.json'
 cluster=ClusterConfig.from_file(DATA/'clusters/hbf_arch_v1'/clusterfile)
 psla=PSLAConfig.from_file(DATA/'psla/hbf_arch_v1'/f'{model}.json');env=simpy.Environment()
 profile='a2_b200_hbf_sram_v1.json' if arch=='a2' else 'a3_b200_h3_hbm_hbf_v1.json'
 engine=LLMEngine(env=env,block_size=16,batching='paged-attn',kv_transfer_config=cluster.effective_kv_transfer(),psla_config=psla,cluster_config=cluster,hardware=ctx,parallel_config=cluster.parallel_config,prefill_worker_pool_type='round_robin',decode_worker_pool_type='round_robin',max_parallem_sum=256,latency_backend_type='analytical',prefix_cache_enabled=False,dp_affinity_policy='stable_hash',memory_system_profile_path=str(DATA/'memory_systems/hbf_arch_v1'/profile))
 worker=engine.workers[0];reqs=[Request(i,128,5,block_size=16) for i in range(batch)]
 for req in reqs:req.scheduled_tokens=128
 snapshots=[];times=[]
 for step in range(4):
  if step:
   for req in reqs:req.generation_idx=step;req.num_computed_tokens=128+step-1;req.scheduled_tokens=1
  start=time.process_time();wall=time.perf_counter();latency=worker.dynamic_batch(reqs);times.append({'phase':'prefill' if step==0 else 'decode','cpu_s':time.process_time()-start,'wall_s':time.perf_counter()-wall})
  peers=engine.memory_peers(worker)
  snap={'latency':latency,'components':worker.latency_backend.last_step['components_us'],'peers':[{'rank':w.global_rank,'counter':w._pending_memory_counter,'resources':w._pending_resource_events,'cache':[[[repr(k),e.bytes,e.dirty] for k,e in c.entries.items()] for c in w.memory_system.caches]} for w in peers]}
  snapshots.append(canonical(snap));env.run(until=env.now+latency)
 blob=json.dumps(snapshots,sort_keys=True,separators=(',',':'),allow_nan=False).encode();result.append({'model':mid,'architecture':arch,'batch':batch,'input_tokens_per_request':128,'times':times,'science_sha256':hashlib.sha256(blob).hexdigest(),'simulated_latencies_s':[x['latency'] for x in snapshots]})
 OUT.mkdir(parents=True,exist_ok=True);(OUT/f'{mid}_{arch}_science.json').write_bytes(blob)
 (OUT/'summary.json').write_text(json.dumps({'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=BASE,text=True).strip(),'cases':result},indent=2)+'\n')
 print(mid,arch,json.dumps(times),flush=True)
