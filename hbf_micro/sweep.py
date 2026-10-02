"""Deterministic micro-sweep and disjoint held-out validation, never production replay."""
import argparse,json,math,time,random,os,hashlib
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
from pathlib import Path
from .geometry import Geometry
from .media import DeviceConfig,MediaTiming,PathHop
from .interfaces import MemoryOp,Operation
from .simulator import HBFMicroSimulator
from .policies import POLICIES,PolicyConfig,prepare_policy_trace
from .service import ServiceTable,ServiceQuery

P=4096
# Explicit small reference device; aggregate paper stack bandwidth is NOT
# assigned independently to every hop. Rates and erase are research assumptions.
def device(planes):
    return DeviceConfig(Geometry(1,1,planes,128,64,P),MediaTiming(4e-6,75e-6,1e-3,0.1e-6),
        (PathHop('internal',64e9,0.02e-6,role='internal'),PathHop('base',64e9,0.02e-6,role='base'),
         PathHop('phy',64e9,0.02e-6,role='phy')),topology='micro_internal_reference',
        assumptions=('4us_75us_paper_media_reference','erase1ms_research_assumption','64GBps_serial_hops_research_assumption','register_copy0.1us_assumption'))

def case(row):
    policy=row['policy'];n=row['size_pages'];planes=row['active_planes'];q=row['queue']
    sim=HBFMicroSimulator(device(planes),mapping=policy,gc_enabled=True)
    # Hot-page repetitions expose static placement and runtime queue imbalance.
    sim.preload('foreground',max(n,4)*P)
    ops=[]
    def op(cid,action,obj,offset,size,kind='expert_weight'):
        return MemoryOp(0,'request0','decode',0,'hybrid',kind,action,obj,offset,size,'bf16',0,cid,
                        access_group_id='target' if cid.startswith('target') else 'background',
                        metadata={'lifetime_group':'request0'})
    for i in range(q):
        action=Operation.WRITE if (i+0.5)/max(q,1)<=row['write_fraction'] else Operation.READ
        offset=(i%max(1,int(4/row['load_skew'])))*P
        ops.append(op(f'background{i}',action,'foreground',offset,P,'recurrent_state'))
    if row['operation']=='read':
        # Logical read group, no physical addresses supplied by producer.
        hot=max(1,math.ceil(n/row['load_skew']))
        ops.extend(op(f'target{i}',Operation.READ,'foreground',(i%hot)*P,P) for i in range(n))
    else:ops.append(op('target0',Operation.WRITE,'foreground',0,n*P,'recurrent_state'))
    transformed,aliases,policy_stats=prepare_policy_trace(ops,PolicyConfig(policy,4*P,0),P)
    result=sim.run(transformed)
    by_id={x.op_id:x for x in result.operations}
    target={aliases.get(x.op_id,x.op_id) for x in ops if x.op_id.startswith('target')}
    done=max(by_id[x].completed_at_s for x in target)
    # Includes earlier same-object hazards: timestamp-to-completion is the
    # service of an externally queued request. Caller must not add queue twice.
    eligible=0.0
    array=[e for e in result.events if e['resource'].endswith('/array') and e['command_id'].split(':page:')[0] in target]
    bins={round(e['started_s']/4e-6,6) for e in array}
    return {**row,'latency_s':done-eligible,'layout_wave_amplification':result.layout_read_wave_amplification.get('group:target'),
            'read_start_epochs':len(bins) if row['operation']=='read' else None,
            'physical_read_bytes':result.stats['physical_read_bytes'],
            'physical_program_bytes':result.stats['physical_program_bytes'],
            'gc_waf':result.stats['gc_waf'],'erase_operations':result.stats['erase_operations'],
            'wear_max':result.wear['maximum'],'policy_stats':policy_stats}

def percentile(v,p):
    v=sorted(v);return v[min(len(v)-1,int((len(v)-1)*p))]

def run(out,workers):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    axes={'size_pages':[1,4,16,64,256,1024], 'active_planes':[1,4,16,64,512],
          'load_skew':[1,2,3,4], 'write_fraction':sorted({0,*[w/q for q in range(1,9) for w in range(q+1)]}), 'queue':list(range(9))}
    keys=list(axes)
    rows=[dict(size_pages=n,active_planes=a,load_skew=s,write_fraction=(w/q if q else 0),queue=q,policy=p,operation=op) for p,op,n,a,s,q in product(POLICIES,['read','write'],axes['size_pages'],axes['active_planes'],axes['load_skew'],axes['queue']) for w in range(q+1)]
    start=time.perf_counter()
    measured=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        with (out/'training_rows.jsonl').open('w') as log:
            for r in pool.map(case,rows,chunksize=8):
                measured.append(r);log.write(json.dumps(r)+'\n')
                if len(measured)%1000==0:print(json.dumps({'training_done':len(measured),'total':len(rows)}),flush=True)
    table={'schema':'hbf-service-table/0.2','page_bytes':P,'axes':axes,'rows':measured,
           'domain':{'geometry':'one stack/one die; active planes varied;128blocks/plane*64pages/block',
                     'device':asdict(device(1)), 'queue_semantics':'same-time outstanding mixed one-page requests preceding target',
                     'initial_state':'preloaded, mostly erased; not GC steady-state',
                     'policy_scope':'related_work_inspired_reference_not_exact_reproduction',
                     'large_transfers':'serial fixed-quantum composition; validate separately'},
           'build_wall_s':time.perf_counter()-start, 'implementation_sha256':{n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in ['sweep.py','media.py','scheduler.py','geometry.py','mapping.py','policies.py','gc.py','wear.py','stats.py','simulator.py']}}
    table_path=out/'service_table.json';table_path.write_text(json.dumps(table,separators=(',',':'))+'\n')
    # Unseen sizes, skews, mixes, and queues. No tuning from held-out labels.
    rng=random.Random(20260928)
    holdout=[]
    for i in range(180):
        holdout.append({'policy':POLICIES[i%3],'operation':['read','write'][i%2],
            'size_pages':rng.choice([5,10,20,40,80,160,320,640]),'active_planes':rng.choice([1,4,16,64,512]),
            'load_skew':rng.choice([1.1,1.75,2.5,3.5]),'write_fraction':rng.choice([0.25,0.75]),'queue':rng.choice([1,3,5,7])})
    large=[{'policy':p,'operation':o,'size_pages':n,'active_planes':a,'load_skew':1,'write_fraction':0,'queue':0}
           for p,o,n,a in product(POLICIES,['read','write'],[2048,4096],[4,64,512])]
    with ProcessPoolExecutor(max_workers=workers) as pool:truth=list(pool.map(case,holdout+large,chunksize=2))
    fast=ServiceTable(table_path)
    evaluated=[]
    for i,r in enumerate(truth):
        q=ServiceQuery(r['operation'],r['size_pages']*P,r['active_planes'],r['load_skew'],r['write_fraction'],r['queue'],r['policy'])
        prediction=fast.query(q)
        evaluated.append({**r,'partition':'held_out_interpolation' if i<len(holdout) else 'held_out_large_transfer',
                          'predicted_s':prediction['latency_s'],'relative_error':(prediction['latency_s']-r['latency_s'])/r['latency_s'],
                          'prediction_status':prediction['status']})
    groups={}
    for name in ['held_out_interpolation','held_out_large_transfer']:
        subset=[r for r in evaluated if r['partition']==name];errs=[abs(r['relative_error']) for r in subset]
        groups[name]={'count':len(errs),'mape':sum(errs)/len(errs),'p90_absolute_relative_error':percentile(errs,.9),'max_absolute_relative_error':max(errs),'over10pct':sum(e>.1 for e in errs)}
    report={'groups':groups,'worst_cases':sorted(evaluated,key=lambda r:abs(r['relative_error']),reverse=True)[:20],
            'all_cases':evaluated,'training_rows':len(rows),'no_real_hardware_accuracy_claim':True,
            'formal_release_approved':False,'cache':fast.stats()}
    (out/'heldout_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'training_rows':len(rows),'sweep_wall_s':table['build_wall_s'],'validation':groups}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=2);a=p.parse_args();run(a.out,a.workers)
