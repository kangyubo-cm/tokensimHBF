"""Persistent campaign queue, including explicit user scope amendments."""
import argparse,fcntl,json,os,signal,subprocess,sys,time,shutil,statistics,datetime
from collections import Counter
from pathlib import Path
from .common import read,atomic,sha,utc
ENV={k:'1' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','ARROW_NUM_THREADS']}
def alive(pid,case_id):
    try:return case_id in Path(f'/proc/{pid}/cmdline').read_text().replace('\0',' ') and Path(f'/proc/{pid}/stat').read_text().split()[2]!='Z'
    except (OSError,IndexError):return False
def rss(pid):
    try:return int(next(x.split()[1] for x in Path(f'/proc/{pid}/status').read_text().splitlines() if x.startswith('VmRSS:')))*1024
    except (OSError,StopIteration):return 0
def entry_pids(entry, compute_only=False):
    parent=entry.get('pid')
    if not parent:return []
    children=[]
    if entry.get('host_slots',1)>1:
        info=Path(entry['output'])/'host_workers.json'
        try:
            data=read(info)
            if data['parent_pid']==parent and data['case_id']==entry['case_id']:
                group=os.getpgid(parent)
                for row in data['compute_workers']:
                    pid=row['pid'];proc=Path('/proc')/str(pid)
                    if proc.stat().st_uid==os.getuid() and os.getpgid(pid)==group and alive(pid,entry['case_id']):children.append(pid)
        except (FileNotFoundError,ProcessLookupError,KeyError,json.JSONDecodeError):pass
    return children if compute_only and children else [parent]+children

def group_rss(entry):return sum(rss(pid) for pid in entry_pids(entry))

def resume_priority_pauses(state,amendment):
    policy=(amendment or {}).get('pause_until_cases_terminal')
    if not policy:return False
    entries={e['case_id']:e for e in state['entries'].values()}
    if not all(entries.get(cid,{}).get('state') in ['reviewed','failed'] for cid in policy['until_case_ids']):return False
    changed=False
    for cid in policy['paused_case_ids']:
        e=entries.get(cid)
        if not e or e['state']!='paused_for_priority':continue
        if alive(e['pid'],cid):
            os.kill(e['pid'],signal.SIGCONT);e['state']='running';e['resumed_utc']=utc()
        else:e['state']='failed';e['reason']='paused worker disappeared; output retained'
        changed=True
    return changed

def quantiles(values):
    if not values:return None
    values.sort()
    def q(p):
        x=(len(values)-1)*p;i=int(x);return values[i]+(values[min(i+1,len(values)-1)]-values[i])*(x-i)
    return {'mean':statistics.fmean(values),'p50':q(.5),'p90':q(.9),'p99':q(.99),'max':values[-1]}
def postcheck(entry):
    out=Path(entry['output']);summary=read(out/'summary.json');case=read(out/'case.json')
    if summary['state']!='succeeded':raise ValueError(summary.get('reason'))
    host=case['runtime'].get('host_execution',{})
    expected=host['expected'] if host.get('mode')=='dp_shard' else case['smoke_expected'] if entry['smoke'] else case['trace']
    totals=Counter();lat={k:[] for k in ['ttft_s','tpot_s','e2e_s']};ids=set()
    with (out/'requests.jsonl').open() as f:
        for line in f:
            row=json.loads(line)
            if row['id'] in ids or row['status']!='succeeded' or row['produced_output_tokens']!=row['requested_output_tokens']:raise ValueError('request final inconsistent')
            ids.add(row['id']);totals['requests']+=1;totals['input_tokens']+=row['requested_input_tokens'];totals['output_tokens']+=row['produced_output_tokens']
            for k in lat:
                if row.get(k) is not None:lat[k].append(row[k])
    for name,key in [('requests','request_count'),('input_tokens','input_tokens'),('output_tokens','output_tokens')]:
        if totals[name]!=expected[key] or totals[name]!=summary[name]:raise ValueError('postcheck total '+name)
    expected_ranks=case['model']['tp'] if host.get('mode')=='dp_shard' else 8
    if len(summary['workers'])!=expected_ranks or summary['worker_threads']!=1:raise ValueError('rank/thread count')
    if host.get('mode')=='dp_shard' and {w['rank'] for w in summary['workers']}!={host['dp_rank']*case['model']['tp']+i for i in range(case['model']['tp'])}:raise ValueError('wrong DP rank ownership')
    if summary['related_work_modules_loaded'] or summary['gc']['latency'] is not None:raise ValueError('forbidden mechanism/GC')
    aggregate={'case_id':summary['case_id'],'model':case['model']['id'],'architecture':case['architecture']['id'],'trace':case['trace']['id'],'scope':summary['scope'],
        'postcheck':'passed','postchecked_utc':utc(),'counts':dict(totals),'latency_s':{k:quantiles(v) for k,v in lat.items()},
        'virtual_duration_s':summary['virtual_duration_s'],'output_tokens_per_simulated_s':totals['output_tokens']/summary['virtual_duration_s'],
        'wall_s':summary['wall_s'],'peak_rss_kib':summary['peak_rss_kib'],'counter_sum_across_8_ranks':summary['node_counter_sum'],
        'gc':summary['gc'],'policy':summary['policy'],'storage':summary.get('storage'),'configuration_sha256':case['configuration_sha256'],'code_commit':case['code']['commit'],
        'windows':{name:str(out/(name+'.jsonl')) for name in ['dynamic_batch_windows','operator_windows','memory_link_windows','counter_windows']}}
    atomic(out/'postcheck.json',aggregate);return aggregate

def selected_cases(manifest, stage, amendment=None):
    if amendment is not None:
        if amendment['mode']!='merged_formal':raise ValueError('unknown scope amendment')
        by_id={c['case_id']:c for c in manifest['cases']}
        active=amendment['active_case_ids'];priority=amendment['priority_case_ids']
        expected={c['case_id'] for c in manifest['cases'] if c['model'] not in amendment['excluded_models'] and c['case_id'] not in set(amendment.get('excluded_case_ids',[]))}
        if len(active)!=len(set(active)) or set(active)!=expected:raise ValueError('invalid amended case set')
        if len(priority)!=len(active) or set(priority)!=set(active):raise ValueError('invalid amended priority')
        return [by_id[cid] for cid in priority]
    return [c for c in manifest['cases'] if c['case_id'] in manifest['smoke_ids']] if stage=='smoke' else [c for c in manifest['cases'] if c['batch']==(1 if stage=='formal32' else 2)]

def case_phase(case, stage):
    return {1:'formal32',2:'followup16',3:'ssd20'}[case['batch']] if stage=='formal_active' else stage

def selected_entries(state, selected, stage):
    keys={case_phase(c,stage)+':'+c['case_id'] for c in selected}
    return [e for k,e in state['entries'].items() if k in keys]

def add_manifests(manifest, amendment):
    """Append frozen additions without changing the historical base manifest."""
    merged=dict(manifest);merged['cases']=list(manifest['cases']);known={c['case_id'] for c in merged['cases']}
    for extra in (amendment or {}).get('additional_manifests',[]):
        if sha(extra['file'])!=extra['sha256']:raise ValueError('additional manifest identity mismatch')
        addition=read(extra['file'])
        for c in addition['cases']:
            if c['case_id'] in known:raise ValueError('duplicate appended case')
            known.add(c['case_id']);merged['cases'].append(c)
    return merged

def initial_reservation_bytes(case):
    return float(case.get('initial_reservation_gib',3))*(1<<30)

def sync_external(root,manifest,amendment,state):
    """The server alone owns global state; external hosts publish mailboxes."""
    heartbeat=root/'external_heartbeat.json'
    updates=read(heartbeat).get('cases',{}) if heartbeat.exists() else {}
    changed=False
    for c in manifest['cases']:
        if (amendment or {}).get('execution_hosts',{}).get(c['case_id'])!='local_wsl':continue
        phase=case_phase(c,'formal_active');key=phase+':'+c['case_id'];out=root/'external_results'/c['case_id']
        e=state['entries'].get(key)
        if e is None:
            e={'case_id':c['case_id'],'phase':phase,'smoke':False,'host':'local_wsl','output':str(out),'state':'assigned_local','started_utc':None}
            state['entries'][key]=e;changed=True
        if e['state'] in ['reviewed','failed']:continue
        update=updates.get(c['case_id'],{})
        if update:
            if e.get('external_updated_utc')!=update.get('updated_utc'):changed=True
            status='running_external' if update.get('state')=='running' else 'collecting_external' if update.get('state') in ['reviewed','failed'] else 'assigned_local'
            if e['state']!=status:e['state']=status;changed=True
            e['external_progress']=update.get('progress',{});e['executor_pid']=update.get('pid');e['started_utc']=update.get('started_utc');e['external_updated_utc']=update.get('updated_utc')
        receipt=out/'receipt.json'
        if receipt.exists():
            try:
                received=read(receipt)
                if received['source_case_sha256']!=c['sha256']:raise ValueError('external source-case binding differs')
                if read(out/'case.json')!=read(c['file']):raise ValueError('external case content differs')
                summary=read(out/'summary.json')
                if summary['state']!='succeeded':raise ValueError(summary.get('reason','external worker failure'))
                postcheck(e);e['state']='reviewed';e['reason']=None
            except Exception as exc:e['state']='failed';e['reason']='external postcheck: '+str(exc)
            e['finished_utc']=utc();changed=True
    return changed

def held_case_ids(manifest, state, amendment):
    policy=(amendment or {}).get('defer_until_priority_complete')
    if not policy:return set()
    active=set((amendment or {}).get('active_case_ids',[c['case_id'] for c in manifest['cases']]))
    priority=[c for c in manifest['cases'] if c['case_id'] in active
              and c['model'] in policy['priority_models']
              and (not policy.get('priority_architectures') or c['architecture'] in policy['priority_architectures'])]
    entries={e['case_id']:e for e in state['entries'].values() if not e.get('smoke')}
    if priority and all(entries.get(c['case_id'],{}).get('state') in ['reviewed','failed'] for c in priority):return set()
    return {c['case_id'] for c in manifest['cases'] if c['case_id'] in active and c['model'] in policy['deferred_models']}

def priority_cpu_plan(manifest,state,policy):
    if not policy:return {}
    cases={c['case_id']:c for c in manifest['cases']}
    running=[e for e in state['entries'].values() if e['state']=='running' and e.get('pid')]
    def preferred(e):
        c=cases.get(e['case_id'],{})
        return policy.get('enabled',True) and c.get('model') in policy['priority_models'] and (not policy.get('priority_architectures') or c.get('architecture') in policy['priority_architectures'])
    primary=[e for e in running if preferred(e)]
    preferred_traces=policy.get('preferred_traces',[])
    primary.sort(key=lambda e:(cases.get(e['case_id'],{}).get('trace') not in preferred_traces,e['case_id']))
    tasks=[]
    for e in primary:
        pids=entry_pids(e,compute_only=True)
        # Reserve all bundle CPU slots before its children start; the parent
        # then inherits their union and each child takes one member.
        if pids==[e['pid']] and e.get('host_slots',1)>1:pids=pids*e['host_slots']
        tasks.extend((e,pid) for pid in pids)
    groups=policy['physical_core_groups'];count=min(len(tasks),int(policy['max_priority_physical_cores']))
    if count<0 or count>=len(groups):raise ValueError('invalid priority CPU pool')
    first={cpu for group in groups[:count] for cpu in group};rest={cpu for group in groups[count:] for cpu in group}
    masks={pid:rest for e in running if not preferred(e) for pid in entry_pids(e)}
    for i,(entry,pid) in enumerate(tasks):
        if policy.get('one_worker_per_core'):
            group=groups[i] if i<count else groups[count-1-(i-count)%count]
            masks.setdefault(pid,set()).add(group[0] if i<count else group[-1])
        else:masks[pid]=first
    for e in primary:
        if e['pid'] not in masks:masks[e['pid']]=set().union(*(masks[p] for p in entry_pids(e,compute_only=True)))
    return masks

def apply_priority_cpu_plan(manifest,state,amendment):
    policy=(amendment or {}).get('host_cpu_priority')
    if not policy:return
    plan=priority_cpu_plan(manifest,state,policy);applied=0
    identities={pid:e['case_id'] for e in state['entries'].values() if e['state']=='running' for pid in entry_pids(e)}
    for pid,mask in plan.items():
        try:
            command=Path('/proc/'+str(pid)+'/cmdline').read_text().replace('\0',' ')
            if identities[pid] not in command or 'static_p1.run' not in command:continue
            if os.sched_getaffinity(pid)!=mask:os.sched_setaffinity(pid,mask)
            applied+=1
        except (ProcessLookupError,FileNotFoundError):pass
    state['host_cpu_priority']={'priority_models':policy['priority_models'],'max_priority_physical_cores':policy['max_priority_physical_cores'],'applied_running_workers':applied,'priority_architectures':policy.get('priority_architectures'),'one_worker_per_core':policy.get('one_worker_per_core',False),'rule':'disjoint physical-core pools; unused priority cores return to other cases'}

def mature_reservations(state,policy):
    if not policy:return False
    now=datetime.datetime.now(datetime.timezone.utc);changed=False
    for e in state['entries'].values():
        if e['state']!='running' or not e.get('pid') or not e.get('started_utc'):continue
        age=(now-datetime.datetime.fromisoformat(e['started_utc'])).total_seconds()
        progress=Path(e['output'])/'progress.json'
        if age<policy.get('min_age_s',900) or not progress.exists() or time.time()-progress.stat().st_mtime>policy.get('progress_max_age_s',90):continue
        try:
            process=Path('/proc')/str(e['pid'])
            if e['case_id'] not in (process/'cmdline').read_text():continue
            peak=sum(int(next(x.split()[1] for x in (Path('/proc')/str(pid)/'status').read_text().splitlines() if x.startswith('VmHWM:'))) for pid in entry_pids(e))/(1<<20)
            peak=max(peak,read(progress).get('host_peak_rss_kib_observed',0)/(1<<20))
        except (OSError,StopIteration):continue
        reserve=max(policy.get('min_gib',1),e.get('reservation_floor_gib',0),peak*policy.get('factor',1.25))
        if abs(reserve-float(e.get('initial_reservation_gib',3)))>1e-6:
            e['initial_reservation_gib']=reserve;e['reservation_measurement']={'utc':now.isoformat(),'peak_rss_gib':peak,'basis':'mature VmHWM plus headroom; current RSS also enforced'};changed=True
    return changed

def main(root):
    root=Path(root).resolve();manifest=read(root/'manifest.json');repo=Path(manifest['repo'])
    lock=(root/'dispatcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    amendment=read(root/'queue_override.json') if (root/'queue_override.json').exists() else None
    if amendment is not None:
        if amendment['source_manifest_sha256']!=sha(root/'manifest.json'):raise ValueError('scope amendment manifest mismatch')
        manifest=add_manifests(manifest,amendment)
        selected_cases(manifest,'formal_active',amendment)
    statepath=root/'queue_state.json';state=read(statepath) if statepath.exists() else {'stage':'smoke','entries':{},'created_utc':utc()}
    children={};env=os.environ.copy();env.update(ENV)
    for name,sub in [('TMPDIR','tmp'),('XDG_CACHE_HOME','cache'),('PYTHONPYCACHEPREFIX','pycache')]:
        path=root/sub;path.mkdir(exist_ok=True);env[name]=str(path)
    env['PYTHONPATH']=str(repo)
    def persist():state['updated_utc']=utc();atomic(statepath,state)
    def report():
        effective=selected_cases(manifest,state['stage'],amendment) if amendment else manifest['cases']
        active={c['case_id'] for c in effective}
        counts={phase:dict(Counter(e['state'] for e in state['entries'].values() if e['phase']==phase and (e.get('smoke') or e['case_id'] in active))) for phase in ['smoke','formal32','followup16','ssd20']}
        historical=dict(Counter(e['state'] for e in state['entries'].values() if not e.get('smoke') and e['case_id'] not in active))
        atomic(root/'progress.json',{'stage':state['stage'],'counts':counts,'historical_counts':historical,'updated_utc':utc(),'resource':state.get('resource'),'warnings':state.get('warnings',[]),'deferred_case_ids':state.get('deferred_case_ids',[]),'host_cpu_priority':state.get('host_cpu_priority'),'formal_first_batch_size':sum(c['batch']==1 for c in effective),'followup_size':sum(c['batch']==2 for c in effective),'ssd_case_count':sum(c['batch']==3 for c in effective),'active_case_count':len(active),'excluded_models':amendment['excluded_models'] if amendment else []})
    while True:
        state['warnings']=[]
        if mature_reservations(state,(amendment or {}).get('mature_reservations')):persist()
        apply_priority_cpu_plan(manifest,state,amendment)
        if sync_external(root,manifest,amendment,state):persist()
        if resume_priority_pauses(state,amendment):persist()
        for key,e in list(state['entries'].items()):
            if e['state'] not in ['running','starting']:continue
            p=children.get(key)
            if p is not None:p.poll()
            status=Path(e['output'])/'status.json'
            s=read(status) if status.exists() else {}
            if s.get('state') in ['succeeded','failed']:
                e['state']=s['state'];e['finished_utc']=utc();e['reason']=s.get('reason')
                if e['state']=='succeeded':
                    try:postcheck(e);e['state']='reviewed'
                    except Exception as exc:e['state']='failed';e['reason']='postcheck: '+str(exc)
                persist()
            elif e.get('pid') and alive(e['pid'],e['case_id']):pass
            else:e['state']='failed';e['reason']='worker exited without final status; output preserved';persist()
        stage=state['stage']
        selected=selected_cases(manifest,stage,amendment)
        if stage in ['complete','blocked_smoke','blocked_followup']:report();break
        phaseentries=selected_entries(state,selected,stage)
        if len(phaseentries)==len(selected) and all(e['state'] in ['reviewed','failed'] for e in phaseentries):
            failures=[e for e in phaseentries if e['state']=='failed']
            atomic(root/(stage+'_gate.json'),{'phase':stage,'passed':not failures,'case_count':len(phaseentries),'failed_ids':[e['case_id'] for e in failures],'utc':utc()})
            state['stage']=('blocked_smoke' if failures else 'formal32') if stage=='smoke' else ('blocked_followup' if failures else 'followup16') if stage=='formal32' else 'complete'
            persist();report();continue
        running=[e for e in state['entries'].values() if e['state']=='running']
        avail=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
        disk=shutil.disk_usage(root).free
        holders=[e for e in state['entries'].values() if e['state'] in ['running','paused_for_priority']]
        reserved=sum(max(float(e.get('initial_reservation_gib',3))*(1<<30),group_rss(e)*1.25) for e in holders)
        running_slots=sum(e.get('host_slots',1) for e in running)
        state['resource']={'running':len(running),'compute_slots':running_slots,'mem_available_gib':avail/(1<<30),'disk_free_gib':disk/(1<<30),'worker_reserved_gib':reserved/(1<<30)}
        limit=8 if stage=='smoke' else (amendment or {}).get('target_workers',manifest['workers'])
        held=held_case_ids(manifest,state,amendment)
        if held:state['deferred_case_ids']=sorted(held)
        else:state.pop('deferred_case_ids',None)
        for c in selected:
            if c['case_id'] in held:continue
            phase=case_phase(c,stage)
            key=phase+':'+c['case_id']
            if key in state['entries']:continue
            if (amendment or {}).get('execution_hosts',{}).get(c['case_id'],'server')!='server':continue
            slots=int(c.get('host_slots',1))
            if running_slots+slots>limit:continue
            floor=float((amendment or {}).get('model_reservation_floor_gib',{}).get(c['model'],0))
            reservation=max(initial_reservation_bytes(c),floor*(1<<30))
            if reserved+reservation>manifest['ram_budget_gib']*(1<<30) or avail-reservation<manifest['hostfree_gib']*(1<<30) or disk<manifest['disk_floor_gib']*(1<<30):
                state['warnings'].append('resource admission paused; existing workers preserved');break
            if sha(c['file'])!=c['sha256']:raise ValueError('case mutated '+c['case_id'])
            worker_repo=Path(read(c['file'])['code']['root'])
            worker_env=env.copy();worker_env['PYTHONPATH']=str(worker_repo)
            out=root/'results'/phase/c['case_id'];e={'case_id':c['case_id'],'phase':phase,'smoke':stage=='smoke','output':str(out),'state':'starting','started_utc':utc(),'initial_reservation_gib':reservation/(1<<30),'reservation_floor_gib':floor,'host_slots':slots}
            if out.exists():raise FileExistsError('unregistered output exists: '+str(out))
            state['entries'][key]=e;persist()
            cmd=[sys.executable,'-m','research.hbf_campaign.static_p1.run','--case',c['file'],'--output',str(out),'--repo',str(worker_repo)]+(['--smoke'] if stage=='smoke' else [])
            logs=root/'launcher_logs';logs.mkdir(exist_ok=True)
            preexec=None
            policy=(amendment or {}).get('host_cpu_priority')
            if policy:
                planning=dict(state);planning['entries']=dict(state['entries']);planning['entries'][key]={**e,'state':'running','pid':-1}
                mask=priority_cpu_plan(manifest,planning,policy).get(-1)
                if mask:preexec=lambda mask=mask:os.sched_setaffinity(0,mask)
            with (logs/(phase+'-'+c['case_id']+'.log')).open('a') as log:p=subprocess.Popen(cmd,cwd=worker_repo,env=worker_env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,preexec_fn=preexec)
            children[key]=p;e.update(pid=p.pid,state='running');running.append(e);running_slots+=slots;reserved+=reservation;avail-=reservation;persist()
        report();time.sleep(15)
    return 0
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();raise SystemExit(main(a.root))
