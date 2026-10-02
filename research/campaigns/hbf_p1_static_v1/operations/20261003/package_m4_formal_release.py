from pathlib import Path
import json,subprocess,tarfile,hashlib,csv,time,shutil
R=Path('/public/home/scnpaqqpka/HBFidea_cancon_v1');PUB=Path('/public/home/scnpaqqpka/HBFidea/m4_formal_release_241ae4');PUB.mkdir(exist_ok=True)
CODE='241ae4eca611e134783b690b92475e6ea9042281';rows=[];bound={};assets=[]
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
for out in sorted((R/'results_hpc').glob('m4-*')):
 c=json.loads((out/'case.json').read_text());s=json.loads((out/'summary.json').read_text())
 assert c['code']['commit']==CODE and s['state']=='succeeded'
 assert c['model']['id']=='M4' and c['architecture']['id'] in ['A1','A3'] and not c['serving']['prefix_cache'] and c['serving']['target_qps_node']==4
 expected=c['trace'];n=inputs=outputs=0
 for line in (out/'requests.jsonl').open():
  q=json.loads(line);assert q['status']=='succeeded' and q['produced_output_tokens']==q['requested_output_tokens'];n+=1;inputs+=q['requested_input_tokens'];outputs+=q['produced_output_tokens']
 assert (n,inputs,outputs)==(expected['request_count'],expected['input_tokens'],expected['output_tokens'])==(s['requests'],s['input_tokens'],s['output_tokens'])
 assert all((out/(a+'.jsonl')).stat().st_size>0 for a in ['operator_windows','memory_link_windows','counter_windows','dynamic_batch_windows','capabilities'])
 row={'case':out.name,'architecture':c['architecture']['id'],'trace':expected['id'],'requests':n,'input_tokens':inputs,'output_tokens':outputs,'code_commit':CODE,'configuration_sha256':c['configuration_sha256'],'source_output':str(out),'formal_full_official_trace':True,'review':'passed','summary':s}
 for f in [c['trace']['plan_file'],c['model']['profile_file'],c['runtime']['model_psla_file'],c['runtime']['cluster_file'],c['runtime']['memory_system_profile_file'],c['fabric']['profile_file']]:bound[f]=str(Path(f))
 asset=PUB/(out.name+'-full-results-241ae4.tar.gz')
 if not asset.exists():
  tmp=asset.with_suffix('.gz.partial')
  with tarfile.open(tmp,'w:gz',compresslevel=1) as tar:tar.add(out,arcname=out.name)
  tmp.replace(asset)
 sha=digest(asset);assets.append({'name':asset.name,'bytes':asset.stat().st_size,'sha256':sha,'contents':'allcasefiles+allshards+allfinegrainedstreams','case':out.name})
 row['asset']=asset.name;row['asset_sha256']=sha;rows.append(row)
 print('PACKAGED',out.name,asset.stat().st_size,flush=True)
assert len(rows)==8
source=PUB/'tokensimHBF-source-241ae4.tar'
if not source.exists():subprocess.run(['git','archive','--format=tar',CODE,'-o',str(source)],cwd=R/'repo',check=True)
code=PUB/'tokensimHBF-source-inputs-241ae4.tar.gz'
if not code.exists():
 with tarfile.open(code,'w:gz',compresslevel=1) as tar:
  tar.add(source,arcname=source.name)
  for f in bound:tar.add(f,arcname='bound_inputs/'+str(Path(f).relative_to(R)))
  for f in ['pack_runner.py','archive_watcher.py']:tar.add(R/f,arcname='execution/'+f)
assets.append({'name':code.name,'bytes':code.stat().st_size,'sha256':digest(code),'contents':'declaredGitcode+exactexecutedfullplans+model/hardware/cluster/fabricbindings+producer'})
index={'schema':'tokensimhbf-corrected-M4-formal-release-v1','model':'M4NVlabsGDN2-1.3B','scope':'A1/A3 four completeofficialtracesONLY','code_commit':CODE,'authoritative_only_these_eight_cases':True,'historical_wrong_placement_outputs_excluded':True,'private_repository':'kangyubo-cm/tokensimHBF','cases':rows,'assets':assets,'no_truncated_discovery_in_this_release':True}
(PUB/'M4_FORMAL_INDEX.json').write_text(json.dumps(index,indent=2)+'\n')
(PUB/'SHA256SUMS').write_text(''.join(x['sha256']+'  '+x['name']+'\n' for x in assets))
(PUB/'READY.json').write_text(json.dumps({'case_count':8,'assets':len(assets),'directory':str(PUB),'code_commit':CODE},indent=2)+'\n')
print('M4 FULL RELEASE PACKAGE READY',sum(a['bytes'] for a in assets),flush=True)
