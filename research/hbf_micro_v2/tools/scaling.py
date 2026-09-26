"""CPU concurrency test of actual TokenSim scheduler+fast backend, no formal cases."""
import os,json,time,argparse,multiprocessing as mp,statistics,traceback
from pathlib import Path
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'

def cpu_order():
    groups={}
    for cpu in sorted(os.sched_getaffinity(0)):
        root=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        key=(int((root/'core_id').read_text()),int((root/'physical_package_id').read_text()))
        groups.setdefault(key,[]).append(cpu)
    cores=[groups[k] for k in sorted(groups)]
    return [x[0] for x in cores]+[v for x in cores for v in x[1:]],len(cores)

class WindowEnd(Exception):pass

class StartWindow:
    def __init__(self,barrier,state,duration):self.barrier,self.state,self.duration=barrier,state,duration
    def wait(self,timeout):
        self.barrier.wait(timeout=timeout)
        self.state['start']=time.perf_counter();self.state['deadline']=self.state['start']+self.duration

def worker(index,cpu,barrier,output,plan,limit):
    try:
        os.sched_setaffinity(0,{cpu})
        from tqdm import tqdm
        tqdm.monitor_interval=0
        from profile_case import run_case
        from hbf_micro.system_backend import FastHybridBackend
        import resource
        state={'events':0,'tokens':0,'start':None,'deadline':None}
        original=FastHybridBackend.estimate_step_latency
        def count(self,requests):
            if state['deadline'] is not None and time.perf_counter()>=state['deadline']:raise WindowEnd()
            value=original(self,requests)
            state['events']+=1;state['tokens']+=self.last_step['tokens']
            return value
        FastHybridBackend.estimate_step_latency=count
        ready=StartWindow(barrier,state,30.0)
        try:
            while True:
                run_case('qwen38_flash_next-hbf_direct-traceA',limit=limit,profile_steps=0,plan_override=plan,ready_barrier=ready)
                ready=None
                if time.perf_counter()>=state['deadline']:break
        except WindowEnd:pass
        threads=int(next(x.split()[1] for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('Threads:')))
        if threads!=1:raise RuntimeError(f'expected one OS thread, saw {threads}')
        output.put({'index':index,'cpu':cpu,'measured_start':state['start'],'measured_end':time.perf_counter(),
                    'steps':state['events'],'input_tokens':state['tokens'],'output_tokens':0,
                    'token_counter_definition':'scheduled prefill plus decode input positions, not generated-only throughput',
                    'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'retained_step_rows':0,
                    'completed':True,'os_threads':threads})
    except BaseException:output.put({'index':index,'error':traceback.format_exc()})

def main(out,plan,limit,repeats):
    dest=Path(out);dest.mkdir(parents=True,exist_ok=True)
    order,cores=cpu_order();context=mp.get_context('spawn');results=[]
    points=[13,20,26,32,40,52]
    for repeat in range(repeats):
        # Reverse the second sweep to expose time/order drift.
        for count in (points if repeat%2==0 else points[::-1]):
            available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
            if available < count*3*2**30+48*2**30:raise RuntimeError('not enough headroom for this benchmark point')
            barrier=context.Barrier(count);q=context.Queue()
            procs=[context.Process(target=worker,args=(i,order[i],barrier,q,plan,limit)) for i in range(count)]
            for p in procs:p.start()
            rows=[q.get(timeout=360) for _ in procs]
            for p in procs:p.join(timeout=5)
            errors=[r for r in rows if 'error' in r]
            if errors:
                (dest/f'failed-{repeat}-{count}.json').write_text(json.dumps(errors,indent=2));raise RuntimeError('scaling worker failed')
            span=max(r['measured_end'] for r in rows)-min(r['measured_start'] for r in rows)
            row={'workers':count,'repeat':repeat,'elapsed_s':span,'events':sum(r['steps'] for r in rows),
                 'tokens':sum(r['input_tokens']+r['output_tokens'] for r in rows),
                 'events_per_s':sum(r['steps'] for r in rows)/span,'tokens_per_s':sum(r['input_tokens']+r['output_tokens'] for r in rows)/span,
                 'sum_peak_rss_GiB':sum(r['peak_rss_kib'] for r in rows)/2**20,'workers_detail':rows}
            results.append(row);(dest/'raw_scaling.json').write_text(json.dumps(results,indent=2)+'\n')
            print(json.dumps({k:v for k,v in row.items() if k!='workers_detail'}),flush=True)
    summary=[]
    for count in points:
        rows=[r for r in results if r['workers']==count]
        rates=[r['events_per_s'] for r in rows]
        summary.append({'workers':count,'median_events_per_s':statistics.median(rates),'min_events_per_s':min(rates),'max_events_per_s':max(rates),
                        'median_tokens_per_s':statistics.median(r['tokens_per_s'] for r in rows),'max_sum_peak_rss_GiB':max(r['sum_peak_rss_GiB'] for r in rows)})
    winner=max(summary,key=lambda r:r['median_events_per_s'])
    final={'physical_cores':cores,'logical_cpus':len(order),'cpu_order':order,'single_thread_per_worker':True,'benchmark':'actual TokenSim scheduler plus fast backend continuously replaying a fixed2048-request diagnostic subset for30 seconds per point; first initialization excluded; repeat initialization included; no idle fast-core drain tail','formal_experiments_executed':0,'request_limit':limit,'repeats':repeats,'summary':summary,'recommended_workers':winner['workers'],'selection_rule':'largest measured median whole-host scheduler steps/s','limits':'workload-specific optimum, not a guarantee for every model/memory footprint; ranges reveal measurement variability'}
    (dest/'recommendation.json').write_text(json.dumps(final,indent=2)+'\n');print(json.dumps(final),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--plan',required=True);p.add_argument('--limit',type=int,default=2048);p.add_argument('--repeats',type=int,default=2);a=p.parse_args();main(a.out,a.plan,a.limit,a.repeats)
