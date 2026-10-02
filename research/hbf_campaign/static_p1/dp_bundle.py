"""One full scientific case, executed as independent original DP partitions."""
import copy,ctypes,datetime,hashlib,json,os,resource,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
from collections import Counter
from .common import read,atomic,sha,utc
from .dp_partition import partition_plan

def _seal(case):
    case.pop('configuration_sha256',None)
    case['configuration_sha256']=hashlib.sha256(json.dumps(case,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return case

def prepare_shards(case,root,smoke):
    dp=case['model']['dp'];source_count=case['smoke_expected']['request_count'] if smoke else case['trace']['request_count']
    if not ((case['model']['id'] in ['M1','M3'] and (case['model']['tp'],dp)==(2,4)) or (case['model']['id']=='M5' and (case['model']['tp'],dp)==(4,2))) or case['serving']['prefix_cache']:raise ValueError('unvalidated bundle geometry')
    if case['fabric']['spec'].get('dp_synchronization') is not False:raise ValueError('coupled DP fabric')
    if sha(case['trace']['plan_file'])!=case['trace']['plan_sha256']:raise ValueError('source plan changed')
    expected=case['smoke_expected'] if smoke else case['trace']
    parts=partition_plan(case['trace']['plan_file'],dp,source_count)
    for field in ['request_count','input_tokens','output_tokens']:
        if sum(p[field] for p in parts)!=expected[field]:raise ValueError('partition conservation: '+field)
    rows=[]
    for rank,part in enumerate(parts):
        child=copy.deepcopy(case);child['case_id']=case['case_id']+f'-dp{rank}'
        child['parent_case_id']=case['case_id'];child['runtime']['host_execution']={'mode':'dp_shard','dp_rank':rank,'dp_size':dp,'source_request_count':source_count,'expected':part}
        child['smoke_expected']=part
        path=root/'shard_configs'/f'dp{rank}.json';atomic(path,_seal(child))
        rows.append({'dp_rank':rank,'case_file':str(path),'case_sha256':sha(path),'case_id':child['case_id'],'expected':part})
    atomic(root/'partition_manifest.json',{'parent_case_id':case['case_id'],'source_plan_sha256':case['trace']['plan_sha256'],'source_request_count':source_count,'shards':rows})
    return rows

def _read_safe(path):
    try:return read(path)
    except (FileNotFoundError,json.JSONDecodeError):return {}

def _rss(pid):
    try:return int(next(x.split()[1] for x in Path(f'/proc/{pid}/status').read_text().splitlines() if x.startswith('VmRSS:')))
    except (FileNotFoundError,StopIteration):return 0

def _parent_guard(parent_pid,cpu):
    ctypes.CDLL(None).prctl(1,signal.SIGTERM,0,0,0)
    if os.getppid()!=parent_pid:os._exit(1)
    os.sched_setaffinity(0,set(cpu) if isinstance(cpu,list) else {cpu})

def run_bundle(case_file,output,repo,smoke=False):
    from .queue import postcheck
    case=read(case_file);output=Path(output);repo=Path(repo)
    if output.exists():raise FileExistsError('bundle output already exists')
    output.mkdir(parents=True);atomic(output/'case.json',case)
    start=time.monotonic();children=[];state='failed';reason=None;peak=0
    atomic(output/'status.json',{'state':'running','case_id':case['case_id'],'pid':os.getpid(),'started_utc':utc()})
    try:
        if subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()!=case['code']['commit']:raise ValueError('bundle code identity differs')
        parts=prepare_shards(case,output,smoke)
        granted=sorted(os.sched_getaffinity(0))
        cpus=case['runtime']['host_execution'].get('cpu_affinity') or [granted[i::len(parts)] for i in range(len(parts))]
        if len(cpus)<len(parts):raise ValueError('bundle needs one granted CPU per DP shard')
        for part in parts:
            out=output/'shards'/str(part['dp_rank']);out.parent.mkdir(exist_ok=True)
            cmd=[sys.executable,'-m','research.hbf_campaign.static_p1.run','--case',part['case_file'],'--output',str(out),'--repo',str(repo)]+(['--smoke'] if smoke else [])
            env=os.environ.copy();env['PYTHONPATH']=str(repo)
            with (output/f'dp{part["dp_rank"]}.log').open('w') as log:
                child=subprocess.Popen(cmd,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,preexec_fn=lambda parent=os.getpid(),cpu=cpus[part['dp_rank']]:_parent_guard(parent,cpu))
            children.append((child,part,out))
        atomic(output/'host_workers.json',{'parent_pid':os.getpid(),'case_id':case['case_id'],'compute_workers':[{'pid':p.pid,'case_id':c['case_id'],'dp_rank':c['dp_rank']} for p,c,_ in children]})
        last_report=0
        while True:
            totals=Counter();times=[];done=0
            for process,part,out in children:
                status=process.poll();summary=_read_safe(out/'summary.json');progress=_read_safe(out/'progress.json')
                if status is not None:
                    if status!=0 or summary.get('state')!='succeeded':raise RuntimeError(f'DP{part["dp_rank"]} failed: '+str(summary.get('reason','see shard log')))
                    done+=1;totals['arrived_requests']+=summary['requests'];totals['succeeded_requests']+=summary['requests'];totals['produced_output_tokens']+=summary['output_tokens'];totals['steps']+=summary['stream_checks']['steps'];times.append(summary['virtual_duration_s'])
                else:
                    for field in ['arrived_requests','succeeded_requests','produced_output_tokens','steps']:totals[field]+=progress.get(field,0)
                    if progress:times.append(progress['sim_time_s'])
            peak=max(peak,_rss(os.getpid())+sum(_rss(p.pid) for p,_,_ in children))
            if time.monotonic()-last_report>=15 or done==len(children):
                atomic(output/'progress.json',{'phase':'simulating' if done<len(children) else 'validating',**dict(totals),'sim_time_s':min(times) if times else 0,'max_dp_sim_time_s':max(times) if times else 0,'dp_shards_done':done,'dp_shards':len(children),'host_peak_rss_kib_observed':peak})
                last_report=time.monotonic()
            if done==len(children):break
            time.sleep(1)
        summaries=[]
        for process,part,out in children:
            postcheck({'output':str(out),'smoke':smoke})
            summaries.append(read(out/'summary.json'))
        workers=[w for s in summaries for w in s['workers']]
        if sorted(w['rank'] for w in workers)!=list(range(8)):raise ValueError('missing/duplicated simulated GPU rank')
        stream_counts=Counter();node=Counter()
        for s in summaries:
            stream_counts.update(s['stream_checks']['event_counts']);node.update(s['node_counter_sum'])
        for name in ['requests','dynamic_batch_windows','operator_windows','memory_link_windows','counter_windows','capabilities']:
            with (output/(name+'.jsonl')).open('wb') as merged:
                for _,_,out in children:
                    with (out/(name+'.jsonl')).open('rb') as source:shutil.copyfileobj(source,merged)
        result=copy.deepcopy(summaries[0])
        for key in ['requests','input_tokens','output_tokens']:result[key]=sum(s[key] for s in summaries)
        result.update(case_id=case['case_id'],scope=f'smoke{result["requests"]}_full_lengths_dp_bundle' if smoke else 'formal_full_official_trace_dp_bundle',state='succeeded',reason=None,
                      virtual_duration_s=max(s['virtual_duration_s'] for s in summaries),simulation_wall_s=time.monotonic()-start,wall_s=time.monotonic()-start,
                      workers=sorted(workers,key=lambda w:w['rank']),node_counter_sum=dict(node),worker_threads=1,
                      peak_rss_kib=max(peak,sum(s['peak_rss_kib'] for s in summaries)+resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                      host_execution={'mode':'dp_bundle','compute_workers':len(children),'orchestrators':1,'peak_memory_semantics':'conservative sum of process high water marks','source_clock_and_ids_preserved':True},completed_utc=utc())
        result['stream_checks']={'arrived':result['requests'],'finalized':result['requests'],'input_tokens':result['input_tokens'],'requested_output_tokens':result['output_tokens'],'produced_output_tokens':result['output_tokens'],'steps':sum(s['stream_checks']['steps'] for s in summaries),'step_output_tokens':sum(s['stream_checks']['step_output_tokens'] for s in summaries),'failures':[],'event_counts':dict(stream_counts),'resource_kinds':sorted(set().union(*(set(s['stream_checks']['resource_kinds']) for s in summaries))),'tensor_classes':sorted(set().union(*(set(s['stream_checks']['tensor_classes']) for s in summaries)))}
        atomic(output/'summary.json',result)
        postcheck({'output':str(output),'smoke':smoke})
        state='succeeded'
    except BaseException as error:
        reason=type(error).__name__+': '+str(error);(output/'error.txt').write_text(traceback.format_exc())
        atomic(output/'summary.json',{'state':'failed','case_id':case['case_id'],'reason':reason,'wall_s':time.monotonic()-start})
    finally:
        for process,_,_ in children:
            if process.poll() is None:process.terminate()
        for process,_,_ in children:
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        atomic(output/'status.json',{'state':state,'case_id':case['case_id'],'reason':reason,'completed_utc':utc()})
    return 0 if state=='succeeded' else 1
