"""Bounded, failure-tolerant discovery queue. Never launches an unvalidated model."""
from pathlib import Path
import argparse, datetime, fcntl, json, os, signal, subprocess, time

def save(path,data):
    p=Path(path);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');os.replace(tmp,p)

def priority(case):
    # Useful anchors and QPS extremes precede the expensive 1M point.
    c=case['context_tokens'];pattern=case['arrival_pattern'];q=case['QPS']
    if c==1048576:return (4,case['model_key'])
    if pattern!='original':return (3,case['model_key'],pattern)
    if q==4:return (0 if c==32768 else 1,case['model_key'])
    return (2,case['model_key'],q)

def validate_binding(binding,case):
    if binding.get('model_key')!=case['model_key']:raise ValueError('new KimiK3 cannot reuse legacy M6 identity')
    if not binding.get('validated') or not binding.get('capacity_aware_deployment'):
        raise ValueError('model/placement binding not yet validated')
    if binding.get('model_source_status')!='official_full_model_geometry':raise ValueError('incomplete model adapter')
    if binding.get('architecture')!='A1' or not binding.get('command'):
        raise ValueError('discovery is A1 only and must execute simulator')
    if binding.get('adapter_commit') is None or binding.get('source_sha256') is None:raise ValueError('exact adapter identity required')
    return True

def initial_budget(case):
    if case['model_key']=='M6_KIMI_K3' and case['context_tokens']==262144:
        return 1200
    return case['host_time_budget_s']

def tail_budget(case, progress, elapsed):
    # Give nearly complete ordinary points their tail; never let1M block hours.
    if case['model_key']!='M6_KIMI_K3' or case['context_tokens']==1048576:return None
    if elapsed>=1200 and progress.get('produced_output_tokens',0)>=.8*case['output_tokens'] and progress.get('succeeded_requests',0)>=.75*case['request_count']:
        return 1800
    return None

class AdoptedProcess:
    """Reattach dispatcher bookkeeping without restarting an independent case."""
    def __init__(self,pid,output):self.pid=pid;self.output=Path(output);self.returncode=None
    def poll(self):
        try:cmd=Path(f'/proc/{self.pid}/cmdline').read_bytes().decode().replace('\0',' ')
        except FileNotFoundError:cmd=''
        if str(self.output) in cmd:return None
        self.returncode=0 if (self.output/'review.json').is_file() else 1
        return self.returncode
    def wait(self,timeout=None):
        start=time.monotonic()
        while self.poll() is None:
            if timeout is not None and time.monotonic()-start>timeout:raise subprocess.TimeoutExpired(str(self.pid),timeout)
            time.sleep(.2)
        return self.returncode

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--max-workers',type=int,default=2);a=p.parse_args()
    root=Path(a.root);root.mkdir(exist_ok=True);lock=(root/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=json.loads((root/'manifest.json').read_text());cases=sorted(manifest['cases'],key=priority)
    statusfile=root/'queue_state.json';state=json.loads(statusfile.read_text()) if statusfile.exists() else {'cases':{},'models_waiting':{}}
    running={};allowed=set(range(26))-{20,23,24};allowed|={i+26 for i in allowed};os.sched_setaffinity(0,allowed)
    for cid,row in state['cases'].items():
        if row['state']!='running':continue
        out=Path(row['output']);binding=json.loads((out/'model_binding.json').read_text())
        elapsed=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(row['started_utc'])).total_seconds()
        running[cid]={'process':AdoptedProcess(row['pid'],out),'start':time.monotonic()-elapsed,'budget':initial_budget(row['case']),'log':(out/'run.log').open('ab'),'output':str(out),'reservation':binding.get('host_ram_reservation_gib',24)}
        row['dispatcher_adopted_pid_without_restart']=row['pid']
    while True:
        for cid,row in list(running.items()):
            proc=row['process'];elapsed=time.monotonic()-row['start'];exitcode=proc.poll()
            if exitcode is None and elapsed>=row['budget'] and row['budget']<1800:
                p=Path(row['output'])/'simulator/progress.json'
                if p.is_file() and time.time()-p.stat().st_mtime<90:
                    progress=json.loads(p.read_text());extended=tail_budget(state['cases'][cid]['case'],progress,elapsed)
                    if extended:
                        row['budget']=extended
                        state['cases'][cid]['tail_extension']={'host_budget_s':extended,'reason':'>=80% outputs and>=75% requests complete; finish tail without changing science','observed_progress':progress}
            timedout=elapsed>row['budget']
            if exitcode is None and not timedout:continue
            if timedout and exitcode is None:
                os.killpg(proc.pid,signal.SIGINT)
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                kind='incomplete_host_time_budget'
            else:
                review=Path(row['output'])/'review.json'
                kind='reviewed_discovery_complete' if exitcode==0 and review.is_file() else 'failed_output_preserved'
            state['cases'][cid].update(state=kind,exit_code=proc.returncode,host_elapsed_s=elapsed)
            row['log'].close();del running[cid];save(statusfile,state)
        for case in cases:
            if len(running)>=a.max_workers:break
            cid=case['case_id']
            if cid in state['cases']:continue
            bindpath=root/'bindings'/(case['model_key']+'.json')
            if not bindpath.exists():state['models_waiting'][case['model_key']]='missing validated model/deployment binding';continue
            binding=json.loads(bindpath.read_text())
            try:
                validate_binding(binding,case)
                state['models_waiting'].pop(case['model_key'],None)
            except ValueError as err:state['models_waiting'][case['model_key']]=str(err);continue
            free=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))/2**20
            reserve=binding.get('host_ram_reservation_gib',16)
            committed=sum(x['reservation'] for x in running.values())
            if free-reserve-committed<48:continue
            out=root/'results'/(cid+binding.get('output_attempt_suffix',''))
            if out.exists():raise RuntimeError('never overwrite frozen attempt '+str(out))
            out.mkdir(parents=True);save(out/'discovery_case.json',case);save(out/'model_binding.json',binding)
            cmd=[str(x).replace('{case}',str(out/'discovery_case.json')).replace('{output}',str(out)) for x in binding['command']]
            env={**os.environ,**{name:'1' for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']},'TMPDIR':str(root/'tmp')};(root/'tmp').mkdir(exist_ok=True)
            log=(out/'run.log').open('ab');proc=subprocess.Popen(cmd,cwd=binding['code_root'],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
            running[cid]={'process':proc,'start':time.monotonic(),'budget':initial_budget(case),'log':log,'output':str(out),'reservation':reserve}
            state['cases'][cid]={'state':'running','pid':proc.pid,'output':str(out),'case':case,'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'effective_initial_host_budget_s':initial_budget(case)};save(statusfile,state)
        state['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save(statusfile,state)
        if len(state['cases'])==len(cases) and not running:break
        time.sleep(10)
if __name__=='__main__':main()
