"""Calibrate integer program-wave breakpoints; validate with a fresh split."""
import json,sys,random
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from hbf_micro.sweep import case,P,percentile
from hbf_micro.service import ServiceTable,ServiceQuery

def main():
    folder=ROOT/'research/hbf_micro_v2/tables';path=folder/'service_table.json'
    table=json.loads(path.read_text());curves={};raw=[]
    for policy in ['naive','flashaccel_like','hbflex_like']:
        for active in [1,4,16,64,512]:
            width=1 if policy=='naive' else active;measured=[]
            for n in [1,width,2*width]:
                row=case(dict(policy=policy,operation='write',size_pages=n,active_planes=active,load_skew=1,write_fraction=0,queue=0));raw.append(row);measured.append(row['latency_s'])
            first,one,two=measured
            curves[f'{policy}:{active}']={'parallel_planes':width,'first_page_s':first,'wave_period_s':two-one,'within_wave_page_s':(one-first)/(width-1) if width>1 else 0}
    table['write_wave_curves']=curves
    table['write_wave_curve_definition']='No-background program waves: first_page + full_waves*period + last_wave_pages*ingress_slope; calibrated at1,P,2P. Queued mixtures retain multidimensional table.'
    path.write_text(json.dumps(table,separators=(',',':'))+'\n')
    (folder/'write_wave_calibration.json').write_text(json.dumps(raw,indent=2)+'\n')
    rng=random.Random(20260929)
    queries=[dict(policy=['naive','flashaccel_like','hbflex_like'][i%3],operation=['read','write'][i%2],size_pages=rng.choice([5,9,17,33,65,129,257,513,777]),active_planes=rng.choice([1,4,16,64,512]),load_skew=rng.choice([1.2,1.8,2.75,3.25]),write_fraction=rng.choice([.2,.4,.6,.8]),queue=rng.choice([0,1,3,4,6,7])) for i in range(240)]
    large=[dict(policy=p,operation=o,size_pages=n,active_planes=a,load_skew=1,write_fraction=0,queue=0) for p in ['naive','flashaccel_like','hbflex_like'] for o in ['read','write'] for n in [1400,2305,3073] for a in [4,64,512]]
    with ProcessPoolExecutor(max_workers=20) as pool:truth=list(pool.map(case,queries+large,chunksize=2))
    fast=ServiceTable(path);evaluated=[]
    for i,row in enumerate(truth):
        pred=fast.query(ServiceQuery(row['operation'],row['size_pages']*P,row['active_planes'],row['load_skew'],row['write_fraction'],row['queue'],row['policy']))
        evaluated.append({**row,'partition':'fresh_heldout' if i<len(queries) else 'fresh_large','predicted_s':pred['latency_s'],'relative_error':(pred['latency_s']-row['latency_s'])/row['latency_s'],'prediction_status':pred['status']})
    groups={}
    for part in ['fresh_heldout','fresh_large']:
        e=[abs(x['relative_error']) for x in evaluated if x['partition']==part]
        groups[part]={'count':len(e),'mape':sum(e)/len(e),'p90_absolute_relative_error':percentile(e,.9),'max_absolute_relative_error':max(e),'over10pct':sum(v>.1 for v in e)}
    out={'training_rows':len(table['rows']),'extra_physical_breakpoint_measurements':len(raw),'heldout_seed':20260929,'groups':groups,'all_cases':evaluated,'worst_cases':sorted(evaluated,key=lambda r:abs(r['relative_error']),reverse=True)[:20],'formal_release_approved':False,'real_hardware_accuracy_claim':False}
    (folder/'heldout_final.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(groups),flush=True)
if __name__=='__main__':main()
