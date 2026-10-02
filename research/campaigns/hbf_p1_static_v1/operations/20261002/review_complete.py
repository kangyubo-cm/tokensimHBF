"""Independent one-pass request/stream checks; incomplete outputs never pass."""
import json
from pathlib import Path

def review(out):
    out=Path(out);case=json.loads((out/'case.json').read_text());s=json.loads((out/'summary.json').read_text())
    assert s['state']=='succeeded',s.get('reason')
    plan={int(x['chat_id']):x for x in map(json.loads,Path(case['trace']['plan_file']).open())}
    seen=set();inputs=outputs=0
    for line in (out/'requests.jsonl').open():
        x=json.loads(line);rid=int(x['id']);assert rid in plan and rid not in seen
        e=plan[rid];assert x['status']=='succeeded'
        assert x['produced_output_tokens']==x['requested_output_tokens']==e['output_length']
        assert x['requested_input_tokens']==e['input_length'];seen.add(rid)
        inputs+=e['input_length'];outputs+=e['output_length']
    assert seen==set(plan)
    assert s['requests']==len(seen) and s['input_tokens']==inputs and s['output_tokens']==outputs
    assert s['gc']['latency'] is None and s['gc']['gc_waf'] is None
    streams=['operator_windows','memory_link_windows','counter_windows','dynamic_batch_windows','capabilities']
    assert all((out/(n+'.jsonl')).stat().st_size>0 for n in streams)
    result={'independent_review':'passed','case_id':case['case_id'],'model':case['model']['id'],'architecture':case['architecture']['id'],'requests':len(seen),'input_tokens':inputs,'output_tokens':outputs,'code_commit':case['code']['commit'],'configuration_sha256':case['configuration_sha256'],'all_request_ids_input_output_lengths_match':True,'fine_grain_streams_preserved':streams,'gc_real_latency_waf_not_modeled':True}
    (out/'manager_independent_review.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    import sys
    print(json.dumps(review(sys.argv[1])))
