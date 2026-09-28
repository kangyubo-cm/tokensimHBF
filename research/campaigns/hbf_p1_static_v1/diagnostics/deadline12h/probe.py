"""Bounded non-formal core-step profile; never publishes a production result."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.environ.update(TOKENSIM_STATIC_QUEUE0='1',TOKENSIM_LAZY_FABRIC='1',TOKENSIM_PERIODIC_UNITS='1',TOKENSIM_EFFECT_CACHE_ENTRIES='2048')
import argparse,sys,json,time,cProfile,pstats,hashlib,resource
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--model',choices=['M1','M3'],required=True);p.add_argument('--arch',choices=['A1','A2','A3'],required=True);p.add_argument('--batch',type=int,default=8);p.add_argument('--prompt',type=int,default=128);p.add_argument('--steps',type=int,default=16);p.add_argument('--host-parallel',action='store_true');p.add_argument('--profile',action='store_true');p.add_argument('--out',required=True);a=p.parse_args()
base=Path(a.repo);sys.path[:0]=[str(base),str(base/'tokensim-hbf')]
import simpy
from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.hardware import HardwareContext
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request
DATA=base/'tokensim-hbf/data';model={'M1':'qwen3.5-35b-a3b-fp8','M3':'kimi-linear-48b-a3b-bf16'}[a.model];arch=a.arch.lower()
ctx=HardwareContext.load(DATA);cluster=ClusterConfig.from_file(DATA/'clusters/hbf_arch_v1'/f'{a.model.lower()}_{arch}_b200_tp2_dp4.json');psla=PSLAConfig.from_file(DATA/'psla/hbf_arch_v1'/f'{model}.json');env=simpy.Environment();profile={'A1':'a1_b200_hbm_cm7v_ssd_v1.json','A2':'a2_b200_hbf_sram_v1.json','A3':'a3_b200_h3_hbm_hbf_v1.json'}[a.arch]
engine=LLMEngine(env=env,block_size=16,batching='paged-attn',kv_transfer_config=cluster.effective_kv_transfer(),psla_config=psla,cluster_config=cluster,hardware=ctx,parallel_config=cluster.parallel_config,prefill_worker_pool_type='round_robin',decode_worker_pool_type='round_robin',max_parallem_sum=256,latency_backend_type='analytical',prefix_cache_enabled=False,dp_affinity_policy='stable_hash',memory_system_profile_path=str(DATA/'memory_systems/hbf_arch_v1'/profile))
from TokenSim.hardware.rank_processes import RankProcesses
pool=RankProcesses(engine,ranks=[0,1],cpus=[int(x) for x in os.environ.get("HBF_RANK_CPUS","0,2").split(",")]) if a.host_parallel else None
worker=engine.workers[0];reqs=[Request(i,a.prompt,a.steps+2,block_size=16) for i in range(a.batch)]
for q in reqs:q.scheduled_tokens=a.prompt
science=[];times=[];prof=cProfile.Profile()
def canonical(v):
 if isinstance(v,dict):return {str(k):canonical(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [canonical(x) for x in v]
 if hasattr(v,'tolist'):return v.tolist()
 if hasattr(v,'item'):return v.item()
 return v
for step in range(a.steps+1):
 if step:
  for q in reqs:q.generation_idx=step;q.num_computed_tokens=a.prompt+step-1;q.scheduled_tokens=1
 cpu=time.process_time();wall=time.perf_counter()
 if a.profile:prof.enable()
 latency=worker.dynamic_batch(reqs)
 if a.profile:prof.disable()
 times.append({'phase':'prefill' if step==0 else 'decode','wall_s':time.perf_counter()-wall,'cpu_s':time.process_time()-cpu})
 science.append(canonical({'latency':latency,'components':worker.latency_backend.last_step['components_us'],'peers':[{'rank':w.global_rank,'counter':w._pending_memory_counter,'resources':w._pending_resource_events} for w in engine.memory_peers(worker)]}))
 env.run(until=env.now+latency)
folder=Path(a.out);folder.mkdir(parents=True,exist_ok=False);blob=json.dumps(science,sort_keys=True,separators=(',',':'),allow_nan=False).encode();(folder/'science.json').write_bytes(blob)
if pool is not None:
 for rank in pool.workers:pool.snapshot(rank)
result={'scope':'non_formal_fixed_core_steps','model':a.model,'arch':a.arch,'batch':a.batch,'decode_steps':a.steps,'prompt_tokens':a.prompt,'native_cache_batches':sum(getattr(w.memory_system,"_cpu_cache_batches",0) for w in engine.workers),'native_kv_batches':sum(getattr(w.memory_system,"_cpu_kv_batches",0) for w in engine.workers),'times':times,'science_sha256':hashlib.sha256(blob).hexdigest(),'compiled_wave_hits':sum(getattr(w.memory_system,'_compiled_wave_hits',0) for w in engine.workers),'compiled_wave_misses':sum(getattr(w.memory_system,'_compiled_wave_misses',0) for w in engine.workers),'maxrss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'profiled':a.profile}
if a.profile:
 prof.dump_stats(str(folder/'profile.pstats'));stats=pstats.Stats(prof);items=[]
 for (file,line,name),(cc,nc,tt,ct,callers) in stats.stats.items():items.append({'file':file.replace(str(base),''),'line':line,'function':name,'calls':nc,'self_s':tt,'cumulative_s':ct})
 result['profile_total_s']=stats.total_tt;result['total_calls']=stats.total_calls;result['top_self']=sorted(items,key=lambda x:x['self_s'],reverse=True)[:25];result['top_cumulative']=sorted(items,key=lambda x:x['cumulative_s'],reverse=True)[:25]
(folder/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'model':a.model,'arch':a.arch,'batch':a.batch,'cpu_s':sum(x['cpu_s'] for x in times),'wall_s':sum(x['wall_s'] for x in times),'top_self':result.get('top_self',[])[:8],'out':str(folder)}),flush=True)

if pool is not None:pool.close()
