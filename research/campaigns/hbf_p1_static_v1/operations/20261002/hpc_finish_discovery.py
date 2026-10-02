"""Post-run review and immutable archive, including diagnostic failed attempts."""
from pathlib import Path
import json,hashlib,subprocess,csv,tarfile
from review_complete import review
R=Path('/public/home/scnpaqqpka/HBFidea')
subprocess.run([str(R/'envs/cpu310/bin/python'),str(R/'jobs/review_discovery.py')],check=True)
corrections=[]
for model in ['M2','K3']:
    for d in json.loads((R/(model+'_DISCOVERY_MANIFEST.json')).read_text())['cases']:
        out=R/'results'/Path(d['hpc_case_file']).stem
        if not out.exists():continue
        frozen=json.loads((out/'case.json').read_text())
        canonical=d.copy();canonical.pop('hpc_case_file',None)
        receipt={'canonical_executed_workload':canonical,'authoritative_executed_plan':frozen['trace'],'correction':'Legacy top-level discovery metadata was from the earlier64-request plan; executed trace and production manifest used the approved16-request fragment. Frozen case and raw output preserved; no simulation change or rerun.','science_counts_source':'trace fields, executed plan, final requests and summary'}
        (out/'DISCOVERY_METADATA_CORRECTION_20261002.json').write_text(json.dumps(receipt,indent=2)+'\n')
        corrections.append({'case':frozen['case_id'],'canonical_requests':d['request_count'],'stale_discovery_requests':frozen.get('discovery',{}).get('request_count')})
(R/'DISCOVERY_METADATA_CORRECTIONS.json').write_text(json.dumps(corrections,indent=2)+'\n')
short=[];incomplete=[]
for row in json.loads((R/'SHORT4_MANIFEST.json').read_text())['cases']:
    try:
        passed=review(row['out']);s=json.loads((Path(row['out'])/'summary.json').read_text())
        req=list(map(json.loads,(Path(row['out'])/'requests.jsonl').open()))
        assert passed['requests']==row['request_count'] and passed['input_tokens']==row['input_tokens'] and passed['output_tokens']==row['output_tokens']
        short.append({**row,'mean_ttft_s':sum(x['ttft_s'] for x in req)/len(req),'mean_e2e_s':sum(x['e2e_s'] for x in req)/len(req),'wall_s':s['wall_s'],'backing_read_bytes':s['node_counter_sum']['h2f_read_bytes'],'backing_write_bytes':s['node_counter_sum']['h2f_write_bytes'],'independent_review':'passed'})
    except Exception as e:incomplete.append({'case':row['case'],'reason':repr(e),'performance':None})
(R/'SHORT4_REVIEW.json').write_text(json.dumps({'matched_short4_only':True,'valid_points':short,'incomplete_or_failed':incomplete,'not_comparable_as_matched_to_initial16':True},indent=2)+'\n')
# Include every original output, failed partials, code, native binaries, plans and all controls.
# Do not delete any server copy after archiving.
archive=R/'completed_discovery_20261002.tar.gz';part=R/'completed_discovery_20261002.tar.gz.partial'
include=['results','cases','inputs','jobs','code','M2_DISCOVERY_MANIFEST.json','K3_DISCOVERY_MANIFEST.json','SHORT4_MANIFEST.json','DISCOVERY_REVIEW.json','DISCOVERY_REVIEW.csv','SHORT4_REVIEW.json','DISCOVERY_METADATA_CORRECTIONS.json','BUDGET.json','ACCOUNT_CORE_HOURS.json']
with tarfile.open(part,'w:gz',compresslevel=1) as tar:
    for name in include:
        tar.add(R/name,arcname=name)
h=hashlib.sha256()
with part.open('rb') as f:
    for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
part.replace(archive)
(R/'completed_discovery_20261002.sha256').write_text(h.hexdigest()+'  '+archive.name+'\n')
(R/'ARCHIVE_COMPLETE.json').write_text(json.dumps({'archive':str(archive),'sha256':h.hexdigest(),'bytes':archive.stat().st_size,'initial16_valid':len(json.loads((R/'DISCOVERY_REVIEW.json').read_text())['valid_points']),'short4_valid':len(short),'short4_incomplete':incomplete,'source_outputs_retained':True,'full_fine_grain_raw_streams_included':True,'code_and_binaries_included':True},indent=2)+'\n')
print('reviewed short4',len(short),'incomplete',len(incomplete),'archive',archive.stat().st_size)
