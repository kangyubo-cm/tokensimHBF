"""One diagnostic full case or explicitly labeled scaling subset; no formal dispatch."""
import os,sys,time,json,resource,cProfile,pstats,io,argparse,contextlib
from pathlib import Path
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'tokensim-hbf')]
import benchmark
from tqdm import tqdm
tqdm.monitor_interval=0
from hbf_micro.system_backend import FastHybridBackend


def run_case(case_id, output=None, limit=None, profile_steps=0, plan_override=None, ready_barrier=None):
    manifest=json.loads((ROOT/'research/hbf_micro_v2/manifest32.json').read_text())
    case=next(x for x in manifest['cases'] if x['case_id']==case_id)
    folder=ROOT/'research/hbf_micro_v2'
    plan=plan_override or case['trace_plan_path']
    count=case['request_count'] if limit is None else min(limit,case['request_count'])
    args=benchmark.build_parser().parse_args(['--model',str(folder/case['model_config']),'--cluster',str(folder/case['cluster']),
        '--hbf_service_profile',str(folder/case['profile']),'--latency_backend','hbf_service','--prefix_cache','off','--batching','paged-attn',
        '--kv_allocation_mode','scheduled','--max_num_batched_tokens','8192','--max_parallem_sum','256','--request_count',str(count),
        '--workload_type','qwen_jsonl','--dataset_path',str(plan),'--qps','4','--data_root',str(ROOT/'tokensim-hbf/data')])
    captured={};old_check=benchmark.check_results;old_estimate=FastHybridBackend.estimate_step_latency
    prof=cProfile.Profile();counter=[0];enabled=[False]
    old_clock=benchmark.LLMEngine.start_debug_clock;measured_start=[None]
    def clock_start(self, wall_start):
        if ready_barrier is not None:ready_barrier.wait(timeout=240)
        measured_start[0]=time.perf_counter()
        return old_clock(self,measured_start[0])
    def timed(self,requests):
        if profile_steps and counter[0]==0:prof.enable();enabled[0]=True
        value=old_estimate(self,requests);counter[0]+=1
        if enabled[0] and counter[0]>=profile_steps:prof.disable();enabled[0]=False
        return value
    def collect(args,requests,engine,model_config,cluster,duration,request_count,prefill_lens,decode_lens,simulator_wall_time):
        unfinished=sum(not r.is_done for r in requests)
        if unfinished:raise RuntimeError(f'{unfinished} unfinished requests')
        produced=sum(r.generation_idx for r in requests);expected=sum(r.decode_len for r in requests)
        if produced!=expected:raise RuntimeError('output token conservation failed')
        captured.update(requests=request_count,input_tokens=sum(r.prefill_len for r in requests),output_tokens=produced,
            simulation_duration_s=duration,simulation_wall_s=simulator_wall_time,
            steps=sum(w.latency_backend.steps for w in engine.workers),
            retained_step_rows=sum(len(w.step_log) for w in engine.workers),
            backend=[w.latency_backend.stats_dict() for w in engine.workers],
            completed=True)
    benchmark.check_results=collect;FastHybridBackend.estimate_step_latency=timed
    benchmark.LLMEngine.start_debug_clock=clock_start
    start=time.perf_counter();cpu=time.process_time()
    try:
        with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):benchmark.main(args)
    finally:
        if enabled[0]:prof.disable()
        benchmark.check_results=old_check;FastHybridBackend.estimate_step_latency=old_estimate
        benchmark.LLMEngine.start_debug_clock=old_clock
    captured.update(measured_start=measured_start[0],measured_end=time.perf_counter(),wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    case_id=case_id,full_trace=limit is None,formal_experiment=False,cprofile_steps=min(profile_steps,counter[0]),
                    host_tokens_per_s=(captured['input_tokens']+captured['output_tokens'])/captured['simulation_wall_s'])
    if profile_steps:
        stream=io.StringIO();pstats.Stats(prof,stream=stream).sort_stats('cumulative').print_stats(35)
        captured['profile_top']=stream.getvalue()
    if output:
        dest=Path(output);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(captured,indent=2)+'\n')
    return captured

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',default='qwen38_flash_next-hbf_direct-traceA');p.add_argument('--out',required=True);p.add_argument('--limit',type=int);p.add_argument('--profile-steps',type=int,default=512);p.add_argument('--plan');a=p.parse_args()
    r=run_case(a.case,a.out,a.limit,a.profile_steps,a.plan)
    print(json.dumps({k:v for k,v in r.items() if k not in ['backend','profile_top']}))
