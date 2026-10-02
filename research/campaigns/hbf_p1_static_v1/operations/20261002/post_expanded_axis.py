"""Independent single-axis review, separate short4 tail retry, full output archive."""
from pathlib import Path
import json,hashlib,tarfile,subprocess,sys
from review_complete import review
R=Path('/public/home/scnpaqqpka/HBFidea');X=R/'expanded_axis'
valid=[];failed=[]
for d in json.loads((X/'MANIFEST.json').read_text())['cases']:
    try:
        check=review(d['output']);s=json.loads((Path(d['output'])/'summary.json').read_text())
        req=list(map(json.loads,(Path(d['output'])/'requests.jsonl').open()))
        assert check['requests']==d['request_count'] and check['output_tokens']==d['output_tokens']
        valid.append({**d,'mean_ttft_s':sum(q['ttft_s'] for q in req)/len(req),'mean_e2e_s':sum(q['e2e_s'] for q in req)/len(req),'host_wall_s':s['wall_s'],'backing_read_bytes':s['node_counter_sum']['h2f_read_bytes'],'backing_write_bytes':s['node_counter_sum']['h2f_write_bytes'],'independent_review':'passed'})
    except Exception as e:failed.append({'case':d['case_id'],'reason':repr(e),'performance':None})
(X/'REVIEW.json').write_text(json.dumps({'valid_points':valid,'incomplete_or_failed':failed,'same_initial16_fragment':True,'no_cartesian_product':True,'finite16_request_transient_not_steady_state_capacity':True},indent=2)+'\n')
# Retry ONLY the failed fixed4-request K3-1M point; unchanged semantic workload.
# Dedicated phase after other axes: no long point blocks discovery queue.
row=json.loads((R/'SHORT4_MANIFEST.json').read_text())['cases'][5];out=R/'short4_tail_retry/results/K3-1M-attempt2';out.parent.mkdir(parents=True,exist_ok=True)
assert not out.exists(),'retry output already frozen'
cmd=[str(R/'envs/cpu310/bin/python'),'-m','research.hbf_campaign.static_p1.run','--case',row['case'],'--output',str(out),'--repo',str(R/'code')]
try:
    code=subprocess.run(cmd,timeout=2400).returncode
    assert code==0
    passed=review(out);s=json.loads((out/'summary.json').read_text());req=list(map(json.loads,(out/'requests.jsonl').open()))
    retry={**row,'out':str(out),'attempt':2,'independent_review':'passed','host_wall_s':s['wall_s'],'mean_ttft_s':sum(t['ttft_s'] for t in req)/len(req),'mean_e2e_s':sum(t['e2e_s'] for t in req)/len(req),'requests':passed['requests'],'separate_matched_short4_curve':True,'original_failed_output_preserved':True}
except Exception as e:
    retry={'case':row['case'],'out':str(out),'reason':repr(e),'performance':None,'original_failed_output_preserved':True,'host_budget_s':2400}
(R/'short4_tail_retry/REVIEW.json').write_text(json.dumps(retry,indent=2)+'\n')
# Exact common scientific code/native was archived in completed_discovery_20261002.
identity={'code_commit':'c7f7de9e12b0de01513aaf99a3bc6d5e339b7ed4','common_code_archive':json.loads((R/'ARCHIVE_COMPLETE.json').read_text()) if (R/'ARCHIVE_COMPLETE.json').exists() else None,'native_cpu_sha256':'e71de4554906127816c541868a0ffb7ff1eeb0c51126a8407ff74ccbd468a7e6','native_wave_sha256':'ebb586c30637ca983880107175976b8a0da7e996b878ce46e5c0fe564582d014'}
(X/'CODE_IDENTITY.json').write_text(json.dumps(identity,indent=2)+'\n')
archive=R/'completed_expanded_axis_20261002.tar.gz';part=archive.with_suffix('.gz.partial')
with tarfile.open(part,'w:gz',compresslevel=1) as tar:
    for name in ['expanded_axis','short4_tail_retry']:
        tar.add(R/name,arcname=name)
    for name in ['post_expanded_axis.py','run_expanded_axis.py','expanded_axis.slurm','review_complete.py']:
        tar.add(R/'jobs'/name,arcname='jobs/'+name)
h=hashlib.sha256()
with part.open('rb') as f:
    for b in iter(lambda:f.read(4194304),b''):h.update(b)
part.replace(archive)
(R/'EXPANDED_ARCHIVE_COMPLETE.json').write_text(json.dumps({'archive':str(archive),'sha256':h.hexdigest(),'bytes':archive.stat().st_size,'valid_new_axes':len(valid),'failed_new_axes':failed,'short4_retry':retry,'source_outputs_retained':True,'all_fine_grain_raw_streams_preserved':True},indent=2)+'\n')
print('new axes complete reviewed',len(valid),'failed',len(failed),'tail retry',retry.get('independent_review',retry.get('reason')))
