"""Full-cohort, one-axis follow-ups. No request filtering, Cartesian sweep or output clipping.

Context is a nominal maximum prompt length, constrained by the native TOTAL
context window. Actual prompt maximum, total maximum, and scale are recorded.
"""
import argparse,copy,hashlib,json,math
from pathlib import Path
NATIVE={'M2':262144,'M6_KIMI_K3':1048576}
CONTEXTS=[32768,98304,262144,524288,1048576]
QPS=[.5,1,2,4,8,16,32,64]
CODE='6e8b6de136882e8b132d0175d218922d34d6fe58'
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def points(native):
 d={}
 for c in CONTEXTS:
  if c>native:continue
  d[(c,4,'original')]={'context':c,'qps':4,'pattern':'original','axes':['context']}
 for q in QPS:
  k=(262144,q,'original')
  if k in d:d[k]['axes'].append('qps')
  else:d[k]={'context':262144,'qps':q,'pattern':'original','axes':['qps']}
 for p in ['smooth','bursty']:d[(262144,4,p)]={'context':262144,'qps':4,'pattern':p,'axes':['burstiness']}
 return list(d.values())
def scale_for(rows,prompt_max,native):
 return min(prompt_max/max(r['input_length'] for r in rows),
            min((native-r['output_length'])/r['input_length'] for r in rows))
def arrival(row,i,q,pattern,burst_size=8):
 if pattern=='original':return float(row['timestamp'])*4/q
 if pattern=='smooth':return i/q
 if pattern=='bursty':return (i//burst_size)*burst_size/q
 raise ValueError('invalid pattern')
def transformed(row,i,s,source_sha):
 r=dict(row);n=max(1,math.floor(row['input_length']*s));r['input_length']=n
 count=(n+15)//16;old=row['hash_ids'];ids=list(old[:count])
 # A deterministic, nonnegative int64 namespace, disjoint from source's small IDs.
 namespace=(int(source_sha[:8],16)&0x7fffffff)<<32
 ids.extend(namespace+(i<<16)+j for j in range(len(ids),count))
 r['hash_ids']=ids;r['workload_original_input_length']=row['input_length']
 r['workload_input_scale']=s;r['workload_derived_padding']='source_sha_namespace_request_ordinal_block_ordinal_v1'
 return r
def write_once(p,data):
 if p.exists():raise FileExistsError(p)
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(data,indent=2)+'\n')
def build(source,templates,local,remote):
 source=Path(source);rows=[json.loads(l) for l in source.open() if l.strip()]
 if len(rows)!=10812 or sum(r['output_length'] for r in rows)!=39472157:
  raise ValueError('not the complete approved thinking cohort')
 if [r['source_index'] for r in rows]!=list(range(len(rows))):raise ValueError('source order/coverage')
 if max(int(x) for r in rows for x in r['hash_ids'])>=1<<32:raise ValueError('padding namespace collision guard')
 source_sha=digest(source);templates=json.loads(Path(templates).read_text());local=Path(local)
 cases=[];plans={};n=len(rows)
 for model,native in NATIVE.items():
  for pt in points(native):
   c,q,pattern=pt['context'],pt['qps'],pt['pattern'];s=scale_for(rows,c,native)
   key=(c,q,pattern,s)
   tag=f'{model.lower()}-input{c}-q{q:g}-{pattern}'
   # Shared immutable input plan when two models' transforms are identical.
   if key not in plans:
    path=local/'inputs'/('full-thinking-'+tag+'.jsonl');path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    input_tokens=out_tokens=mxin=mxtotal=0;last=-1
    with path.open('w',buffering=8*1024*1024) as f:
     for i,row in enumerate(rows):
      r=transformed(row,i,s,source_sha);r['timestamp']=arrival(row,i,q,pattern)
      if r['timestamp']<last or r['input_length']+r['output_length']>native:raise ValueError('arrival/native bound')
      # Output, identity, ancestry and original source clocks are never changed.
      for k in ['output_length','chat_id','parent_chat_id','session_root_id','request_id','source_index','source_timestamp']:
       if r.get(k)!=row.get(k):raise ValueError('source identity or complete output changed')
      if len(r['hash_ids'])!=(r['input_length']+15)//16:raise ValueError('block conservation')
      f.write(json.dumps(r,separators=(',',':'))+'\n');last=r['timestamp']
      input_tokens+=r['input_length'];out_tokens+=r['output_length'];mxin=max(mxin,r['input_length']);mxtotal=max(mxtotal,r['input_length']+r['output_length'])
    meta={'request_count':n,'input_tokens':input_tokens,'output_tokens':out_tokens,
          'max_input_tokens':mxin,'max_total_tokens':mxtotal,'plan_file':remote+'/inputs/'+path.name,
          'plan_path':remote+'/inputs/'+path.name,'plan_sha256':digest(path),
          'arrival_window_s':n/q,'arrival_last_s':last,'target_qps_node':q,'input_scale':s,
          'source_plan_sha256':source_sha,'complete_source_cohort':True,'output_lengths_unchanged':True,
          'request_order_and_sessions_preserved':True,'arrival_pattern':pattern,
          'original_gap_ratios_preserved':pattern=='original','burst_size':8 if pattern=='bursty' else None,
          'context_definition':'nominal_maximum_input_constrained_by_native_input_plus_output_window',
          'nominal_max_input_tokens':c,'lengths_preserved':False,'hashes_original_prefix_preserved':True,
          'padding_is_derived':True,'no_second_scaling':True}
    write_once(path.with_suffix('.jsonl.meta.json'),meta);plans[key]=(path,meta)
   path,meta=plans[key]
   case=copy.deepcopy(templates[model]);case_id='formal-extra-'+tag+'-native-full-v1'
   case['case_id']=case_id;case.pop('configuration_sha256',None);case.pop('discovery',None)
   case['trace']={**meta,'id':'thinking','trace_id':'thinking','source_file':str(source)}
   case['serving'].update(target_qps_node=q,max_context_tokens=native,prefix_cache=False,
                          trace_timestamp_scale=None,trace_target_qps=None)
   case['code'].update(commit=CODE,dirty=False)
   case['smoke_expected']={k:meta[k] for k in ['request_count','input_tokens','output_tokens']}
   case['formal_scope']={'full_official_trace_cohort':True,'full_original_outputs':True,
       'derived_input_length_workload':True,'research_short_window':False,'extra_axes':pt['axes'],
       'native_context_limit':native,'synthetic_stress':False,'no_model_accuracy_claim':True,
       'context_tokens':c,'actual_max_input_tokens':meta['max_input_tokens'],
       'actual_max_total_tokens':meta['max_total_tokens'],'qps':q,'arrival_pattern':pattern}
   case['scheduling']={'deferred':False,'priority':'formal_extra_one_axis','no_short_timeout':True}
   case['capability']={'formal_ready':True,'model_adapter':'existing_validated_c7_hbm_first',
                       'host_equivalence':'HOST_OPT_EQUIVALENCE.json; unchanged science implementation'}
   case['configuration_sha256']=hashlib.sha256(json.dumps(case,sort_keys=True,separators=(',',':')).encode()).hexdigest()
   cp=local/'cases'/(case_id+'.json');write_once(cp,case)
   cases.append({'case_id':case_id,'model':model,'architecture':'A1','trace':'thinking',
     'scope':'extra','case':remote+'/cases/'+cp.name,'repo':case['code']['root'],
     'commit':CODE,'config_sha256':digest(cp),'output':remote+'/results/'+case_id,
     'axes':pt['axes'],'request_count':n,'input_tokens':meta['input_tokens'],
     'output_tokens':meta['output_tokens'],'context_tokens':c,'native_context_limit':native,
     'actual_max_input_tokens':meta['max_input_tokens'],'actual_max_total_tokens':meta['max_total_tokens'],
     'qps':q,'arrival_pattern':pattern,'synthetic_stress':False,'ready':True})
 manifest={'schema':'full-official-cohort-native-one-axis-v1','main_matrix_cases':48,
    'extra_cases':len(cases),'overall_cases':48+len(cases),'no_cartesian_product':True,
    'source_plan_sha256':source_sha,'original_source_request_count':n,'original_output_tokens':39472157,
    'context_requested_ceiling':'native model limit, latest direct user correction',
    'excluded_duplicate_or_unsupported_contexts':{'M2':[524288,1048576]},
    'context_definition':'nominal input maximum, common scale capped so all full outputs fit native TOTAL window',
    'cases':cases}
 write_once(local/'MANIFEST.json',manifest);return manifest
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--source',required=True);a.add_argument('--templates',required=True)
 a.add_argument('--local',required=True);a.add_argument('--remote',required=True);p=a.parse_args()
 m=build(p.source,p.templates,p.local,p.remote);print(json.dumps({'extra_cases':m['extra_cases'],'overall_cases':m['overall_cases'],'full_requests_per_case':10812,'full_outputs_per_case':39472157}))
