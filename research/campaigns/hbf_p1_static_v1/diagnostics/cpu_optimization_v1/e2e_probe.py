"""Non-formal complete-request replay, with the production compact writer."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.environ.update(TOKENSIM_STATIC_QUEUE0='1',TOKENSIM_LAZY_FABRIC='1',TOKENSIM_PERIODIC_UNITS='1',TOKENSIM_EFFECT_CACHE_ENTRIES='2048')
import sys,json,time,resource,argparse,contextlib,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--case',required=True);p.add_argument('--out',required=True);p.add_argument('--native',action='store_true');p.add_argument('--count',type=int,default=4);a=p.parse_args()
os.environ['TOKENSIM_CPU_LAYOUTS']=str(int(a.native));os.environ['TOKENSIM_CPU_KERNELS']=str(int(a.native))
repo=Path(a.repo);out=Path(a.out);out.mkdir(parents=True,exist_ok=False);case=json.loads(Path(a.case).read_text());sys.path[:0]=[str(repo),str(repo/'tokensim-hbf')]
import benchmark
from tqdm import tqdm
tqdm.monitor_interval=0
from research.hbf_campaign.static_p1.argv import case_argv
from research.hbf_campaign.static_p1.writer import CompactWriter
args=benchmark.build_parser().parse_args(case_argv(case,out/'unused'));args.request_count=a.count;args.verbose='none';writer=CompactWriter(out);science={};cpu_counts=[]
def capture(args,requests,engine,model,cluster,duration,request_count,prefill_lens,decode_lens,simulator_wall_time):
 if request_count!=a.count or any(not q.is_done or q.generation_idx!=q.decode_len for q in requests):raise RuntimeError('request/token conservation')
 science.update(duration=duration,requests=[{'id':q.id,'input':q.prefill_len,'output':q.generation_idx,'arrival':q.arrival_at,'ttft':q.prefill_latency,'e2e':q.total_time,'decode_sum':q.decode_time_sum} for q in requests],workers=[{'rank':w.global_rank,'memory':w.memory_system.snapshot(),'lru':[[(repr(k),e.bytes,e.dirty) for k,e in c.entries.items()] for c in w.memory_system.caches]} for w in engine.workers])
 cpu_counts.extend({'rank':w.global_rank,'cache_batches':getattr(w.memory_system,'_cpu_cache_batches',0),'kv_batches':getattr(w.memory_system,'_cpu_kv_batches',0),'native':getattr(w.memory_system,'_cpu_kernels',None) is not None} for w in engine.workers)
benchmark.check_results=capture;cpu=time.process_time();wall=time.perf_counter()
with (out/'run.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):benchmark.main(args,campaign_event_sink=writer)
wall=time.perf_counter()-wall;cpu=time.process_time()-cpu;streams=writer.close()
if streams['arrived']!=a.count or streams['finalized']!=a.count or streams['failures']:raise RuntimeError('stream consistency')
blob=json.dumps(science,sort_keys=True,separators=(',',':')).encode();(out/'science.json').write_bytes(blob)
result={'scope':'validation_four_complete_official_requests_not_formal_result','native':a.native,'case_id':case['case_id'],'requests':a.count,'output_tokens':sum(q['output'] for q in science['requests']),'input_tokens':sum(q['input'] for q in science['requests']),'cpu_s':cpu,'wall_s':wall,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'science_sha256':hashlib.sha256(blob).hexdigest(),'cpu_paths':cpu_counts}
(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
