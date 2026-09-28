"""Compare the full 128-request baseline and DP bundle without merging attempts."""
import json,math,pathlib,datetime,collections
root=pathlib.Path('/home/weipa/HBFidea/runs/smoke')
ignore={'resource_wave_template_hits','resource_wave_template_misses','resource_wave_busy_fallbacks','_cpu_cache_batches','_cpu_kv_batches','compiled_wave_hits','compiled_wave_misses'}
def compare(a,b,path='',errors=None):
 if errors is None:errors=[]
 if isinstance(a,dict) and isinstance(b,dict):
  keys=(set(a)|set(b))-ignore
  for k in sorted(keys):
   if k not in a or k not in b:errors.append([path+'.'+k,'missing']);continue
   compare(a[k],b[k],path+'.'+k,errors)
 elif isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
  if len(a)!=len(b):errors.append([path,'length',len(a),len(b)]);return errors
  for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+str(i),errors)
 elif isinstance(a,(int,float)) and not isinstance(a,bool) and isinstance(b,(int,float)) and not isinstance(b,bool):
  if isinstance(a,int) and isinstance(b,int):
   if a!=b:errors.append([path,a,b]);return errors
  elif not math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-12):
   if path.startswith('.memory_link_windows') and path.endswith('.service_busy_s') and abs(a-b)<=1e-10:return errors
   errors.append([path,a,b])
 elif a!=b:errors.append([path,a,b])
 return errors
rows=[]
for model,arch in [('m1','a3'),('m3','a1')]:
 a=root/f'{model}_{arch}_baseline';b=root/f'{model}_{arch}_bundle';sa=json.loads((a/'summary.json').read_text());sb=json.loads((b/'summary.json').read_text());errors=[]
 for field in ['requests','input_tokens','output_tokens','virtual_duration_s','worker_threads']:
  compare(sa[field],sb[field],'.summary.'+field,errors)
 for x,y in zip(sorted(sa['workers'],key=lambda q:q['rank']),sorted(sb['workers'],key=lambda q:q['rank'])):
  for field in ['rank','replica','model_id','cache_config','residency_ledger','memory_counters','near_occupancy_peak_bytes_per_stack','cache_removals','cache_removed_bytes']:
   compare(x[field],y[field],f'.worker{x["rank"]}.{field}',errors)
 sizes={}
 for name in ['requests','dynamic_batch_windows','operator_windows','memory_link_windows','counter_windows','capabilities']:
  aa=[json.loads(l) for l in (a/(name+'.jsonl')).read_text().splitlines()]
  bb=[json.loads(l) for l in (b/(name+'.jsonl')).read_text().splitlines()]
  keys=['id'] if name=='requests' else ['window','replica_id','rank_id','kind','resource_kind','tensor_class','phase','source_id','status']
  order=lambda r:tuple(str(r.get(k,'')) for k in keys)
  aa.sort(key=order);bb.sort(key=order);sizes[name]=[len(aa),len(bb)]
  compare(aa,bb,'.'+name,errors)
 row={'model':model,'architecture':arch,'requests':128,'baseline_wall_s':sa['wall_s'],'bundle_wall_s':sb['wall_s'],'wall_speedup':sa['wall_s']/sb['wall_s'],'input_tokens':sa['input_tokens'],'output_tokens':sa['output_tokens'],'all_scientific_fields_pass':not errors,'mismatch_count':len(errors),'first_mismatches':errors[:10],'row_counts':sizes,'baseline_case':sa['case_id'],'bundle_case':sb['case_id']}
 rows.append(row);print(json.dumps(row),flush=True)
(root/'paired_validation.json').write_text(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'rows':rows,'floating_tolerance':{'rel':1e-9,'abs':1e-12,'additive_service_busy_only_abs':1e-10}},indent=2))
if any(not x['all_scientific_fields_pass'] for x in rows):raise SystemExit(1)
