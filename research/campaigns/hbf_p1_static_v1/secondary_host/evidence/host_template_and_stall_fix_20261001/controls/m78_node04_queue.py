from pathlib import Path
import json,hashlib,os,signal,time,subprocess,copy

BASE=Path('/home/kyb/HBFidea')
REL=BASE/'releases/m78_rankproc_a3_v1'
CASE_ROOT=BASE/'campaigns/hbf_p1_static_v1/m78_rankproc_a3_v1_cases'
RESULT_ROOT=BASE/'campaigns/hbf_p1_static_v1/results/m78_rankproc_a3_v1'
LOG_ROOT=BASE/'campaigns/hbf_p1_static_v1/logs/m78_rankproc_a3_v1'
RUNTIME_ROOT=BASE/'campaigns/hbf_p1_static_v1/m78_rankproc_a3_v1_runtime_cases'
PYTHON=BASE/'envs/hbf_arch_v1_cpu310/bin/python'
LOG=BASE/'campaigns/hbf_p1_static_v1/M78_NODE04_QUEUE.log'
RUNTIME_ROOT.mkdir(parents=True,exist_ok=True)
LOG_ROOT.mkdir(parents=True,exist_ok=True)

slots=[
 {'name':'slot0','cores':[0,1,2,3,4,5,6,7],'parent_cpu':42,'current':'m8-a3-tracea'},
 {'name':'slot1','cores':[8,9,10,11,12,13,14,15],'parent_cpu':43,'current':'m7-a3-tracea'},
 {'name':'slot2','cores':[16,17,18,19,20,21,23,24],'parent_cpu':44,'current':'m8-a3-thinking'},
]
# Existing paused M7 thinking is resumed into the first freed slot.
paused={
 'name':'m7-a3-thinking',
 'parent':4085295,'coord':4085767,
 'ranks':[4085768,4085769,4085770,4085771,4085772,4085773,4085774,4085775],
 'resumed':True,
}
pending=['m8-a3-coder','m7-a3-coder','m8-a3-traceb','m7-a3-traceb','m7-a3-thinking-ramretry1']

def log(msg):
    with LOG.open('a') as f:
        f.write(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+' '+msg+'\n')

def state(name):
    p=RESULT_ROOT/name/'status.json'
    try: return json.loads(p.read_text()).get('state')
    except Exception: return None

def template_for(name):
    return BASE/'campaigns/hbf_p1_static_v1/m78_template_spill_cases_v1'/(name+'.json')

def launch(name,slot):
    src=template_for(name)
    x=json.loads(src.read_text())
    x['runtime']['rank_process_executor']['host_cpus']=slot['cores']
    x.pop('configuration_sha256',None)
    x['configuration_sha256']=hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    rc=RUNTIME_ROOT/f'{name}.{slot["name"]}.json'
    rc.write_text(json.dumps(x,indent=2)+'\n')
    out=RESULT_ROOT/name
    if out.exists():
        # Never overwrite a terminal successful result.
        st=state(name)
        if st=='succeeded':
            log(f'skip launch {name}: already succeeded')
            return False
        raise RuntimeError(f'output exists for pending {name}: {out}')
    case_repo=Path(x['code']['root'])
    cmd=['taskset','-c',str(slot['parent_cpu']),str(PYTHON),'-m','research.hbf_campaign.static_p1.run',
         '--case',str(rc),'--output',str(out),'--repo',str(case_repo)]
    lf=(LOG_ROOT/f'{name}.log').open('ab')
    host_store=x['runtime']['host_template_storage']
    assert host_store['not_a_simulated_memory_tier']
    host_env={**os.environ,'PYTHONPATH':f'{case_repo}:{case_repo}/tokensim-hbf',
      'TOKENSIM_HOST_TEMPLATE_RESIDENT_ENTRIES':str(host_store['resident_entries_per_rank']),
      'TOKENSIM_HOST_TEMPLATE_RESIDENT_BYTES':str(host_store['resident_bytes_per_rank']),
      'TOKENSIM_HOST_TEMPLATE_SPILL_ROOT':host_store['root'],
      'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'}
    p=subprocess.Popen(cmd,stdout=lf,stderr=subprocess.STDOUT,env=host_env,
                       start_new_session=True)
    slot['current']=name
    log(f'launched {name} pid={p.pid} slot={slot["name"]} cores={slot["cores"]} parent_cpu={slot["parent_cpu"]}')
    return True

def resume_paused(slot):
    for pid,cpu in zip(paused['ranks'],slot['cores']):
        subprocess.run(['taskset','-pc',str(cpu),str(pid)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    subprocess.run(['taskset','-pc',str(slot['parent_cpu']),str(paused['parent'])],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    subprocess.run(['taskset','-pc',str(slot['parent_cpu']),str(paused['coord'])],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    for pid in [paused['parent'],paused['coord'],*paused['ranks']]:
        try: os.kill(pid,signal.SIGCONT)
        except ProcessLookupError: pass
    paused['resumed']=True
    slot['current']=paused['name']
    log(f'resumed {paused["name"]} slot={slot["name"]} cores={slot["cores"]}')

log('queue watcher started')
while True:
    progressed=False
    for slot in slots:
        cur=slot['current']
        st=state(cur)
        if st not in {'succeeded','failed','cancelled','interrupted'}:
            continue
        log(f'slot free: {slot["name"]} current={cur} state={st}')
        if not paused['resumed']:
            resume_paused(slot)
            progressed=True
            continue
        available_gib = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))) / 2**20
        if pending and available_gib < 80:
            # No science parameter changes: this is host-process admission only.
            continue
        while pending:
            nxt=pending.pop(0)
            if state(nxt)=='succeeded':
                continue
            launch(nxt,slot)
            progressed=True
            break
        else:
            slot['current']=None
            log(f'{slot["name"]} idle; queue empty')
    if all(s['current'] is None for s in slots):
        log('all queued M7/M8 A3 work drained')
        break
    time.sleep(60 if not progressed else 5)
