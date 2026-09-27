"""Non-formal proof of DP partition equivalence; no production queue changes."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.environ.update(TOKENSIM_CPU_LAYOUTS='1',TOKENSIM_CPU_KERNELS='1',TOKENSIM_CPU_SERVICE_PACKETS='0',TOKENSIM_STATIC_QUEUE0='1',TOKENSIM_LAZY_FABRIC='1',TOKENSIM_PERIODIC_UNITS='1',TOKENSIM_EFFECT_CACHE_ENTRIES='2048')
import sys,json,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[5];sys.path[:0]=[str(ROOT),str(ROOT/'tokensim-hbf')]
import simpy
from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.hardware import HardwareContext
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request,reset_g_time
from util.request import LLMSource
from compare import diff
DATA=ROOT/'tokensim-hbf/data';CTX=HardwareContext.load(DATA)
def dp(q):
    identity=q.session_root_id or q.chat_id or q.id
    return int.from_bytes(hashlib.sha256(str(identity).encode()).digest()[:8],'big')%4

def run(model,arch,shard=None):
    reset_g_time();env=simpy.Environment()
    name={'M1':'qwen3.5-35b-a3b-fp8','M3':'kimi-linear-48b-a3b-bf16'}[model]
    cluster=ClusterConfig.from_file(DATA/'clusters/hbf_arch_v1'/f'{model.lower()}_{arch.lower()}_b200_tp2_dp4.json')
    psla=PSLAConfig.from_file(DATA/'psla/hbf_arch_v1'/f'{name}.json')
    profile={'A2':'a2_b200_hbf_sram_v1.json','A3':'a3_b200_h3_hbm_hbf_v1.json'}[arch]
    engine=LLMEngine(env=env,block_size=16,batching='paged-attn',kv_transfer_config=cluster.effective_kv_transfer(),psla_config=psla,cluster_config=cluster,hardware=CTX,parallel_config=cluster.parallel_config,prefill_worker_pool_type='round_robin',decode_worker_pool_type='round_robin',max_parallem_sum=256,latency_backend_type='analytical',prefix_cache_enabled=False,dp_affinity_policy='stable_hash',memory_system_profile_path=str(DATA/'memory_systems/hbf_arch_v1'/profile))
    requests=[];sizes=[0]*4;rid=0
    while min(sizes)<3:
        q=Request(rid,256+(rid%3)*128,48+rid%9,block_size=16,arrival_timestamp=len(requests)*.017)
        q.session_root_id='session-'+str(rid//2)
        rank=dp(q)
        if sizes[rank]<3:sizes[rank]+=1;requests.append(q)
        rid+=1
    # Preserve the entire arrival clock and original request IDs even in a
    # shard. Only submission to disjoint DP workers is partitioned.
    original=engine.add_requests
    if shard is not None:
        engine.add_requests=lambda batch: original([q for q in batch if dp(q)==shard]) if any(dp(q)==shard for q in batch) else None
    selected=[q for q in requests if shard is None or dp(q)==shard]
    engine.retain_step_log=False
    env.process(LLMSource(env,engine,requests,4,'constant'))
    start=time.process_time();env.run();cpu=time.process_time()-start;engine.raise_if_failed()
    if any(not q.is_done or q.generation_idx!=q.decode_len for q in selected):raise RuntimeError('incomplete shard')
    return dict(requests={str(q.id):dict(arrival=q.arrival_at,ttft=q.prefill_latency,e2e=q.total_time,decode_sum=q.decode_time_sum,output=q.generation_idx,dp=q.dp_rank) for q in selected},workers={str(w.global_rank):w.memory_system.snapshot() for w in engine.workers if shard is None or w.dp_rank==shard},cpu_s=cpu,duration=env.now)

if __name__=='__main__' and len(sys.argv)>1 and sys.argv[1]=='--worker':
    model,arch,shard,out=sys.argv[2:]
    result=run(model,arch,None if shard=='all' else int(shard))
    Path(out).write_text(json.dumps(result))
    raise SystemExit(0)

if __name__=='__main__':
    rows=[]
    for model,arch in [('M1','A2'),('M3','A3')]:
        base=run(model,arch);parts=[run(model,arch,i) for i in range(4)]
        merged={key:{k:v for p in parts for k,v in p[key].items()} for key in ['requests','workers']}
        errors=diff({k:base[k] for k in merged},merged)
        row=dict(model=model,arch=arch,requests=len(base['requests']),science_pass=not errors,errors=errors[:5],serial_cpu_s=base['cpu_s'],shard_cpu_s=[x['cpu_s'] for x in parts],ideal_compute_only_ratio=base['cpu_s']/max(p['cpu_s'] for p in parts),note='Sequential equivalence test; ratio is NOT measured parallel wall-time speedup.')
        rows.append(row);print(json.dumps(row),flush=True)
    (Path(__file__).parent/'dp_independence.json').write_text(json.dumps(rows,indent=2))
    if not all(r['science_pass'] for r in rows):raise SystemExit(1)
