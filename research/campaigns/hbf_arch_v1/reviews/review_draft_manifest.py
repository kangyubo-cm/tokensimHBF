"""Supervisor review from raw inputs; does not import the session2 validator."""
from pathlib import Path
import collections
import hashlib
import itertools
import json
import math

BASE = Path('/home/kyb/HBFidea/session2/reports')
MANIFEST = BASE / 'b200_prefix_off_draft_manifest.json'
OUT = Path(__file__).with_name('G1_MANIFEST_INDEPENDENT.json')
EXPECTED = {
    'traceA': (43058, 100382715, 18535289),
    'traceB': (172800, 158029113, 15833228),
    'coder': (43011, 247212429, 34763950),
    'thinking': (10812, 51496311, 39472157),
}
MAP = {'M1': (2, 4), 'M2': (8, 1), 'M3': (2, 4), 'M4': (1, 8),
       'M5': (4, 2), 'M6': (8, 1), 'M7': (8, 1), 'M8': (8, 1)}


def canonical(d):
    return json.dumps(d, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False).encode()


def review():
    raw = MANIFEST.read_bytes()
    m = json.loads(raw)
    cells, ids, pri, traces, checks, fabrics = set(), set(), collections.Counter(), {}, [], set()
    assert len(m['cases']) == 128
    for c in m['cases']:
        mid, aid, tid = c['model']['id'], c['architecture']['id'], c['trace']['id']
        cell = (mid, aid, tid)
        assert cell not in cells and c['case_id'] not in ids
        cells.add(cell); ids.add(c['case_id'])
        assert (c['model']['tp'], c['model']['dp']) == MAP[mid]
        assert c['model']['pp'] == c['model']['ep'] == 1
        want_p = 3 if mid in ('M7', 'M8') else 1 if aid in ('A2', 'A3') else 2
        assert c['priority'] == want_p
        pri[want_p] += 1
        s = c['serving']
        for k, v in {'total_gpus': 8, 'target_qps_node': 4, 'prefix_cache': False,
                     'open_loop': True, 'block_tokens': 16, 'max_context_tokens': 131072,
                     'max_active_per_replica': 256, 'max_step_tokens': 8192, 'seed': 0}.items():
            assert s[k] == v, (c['case_id'], k)
        assert s['trace_target_qps'] is None and s['trace_timestamp_scale'] is None
        spec = c['architecture']['spec']
        assert c['architecture']['platform'] == 'B200'
        assert spec['hbm_capacity_bytes_per_gpu'] == {'A0': 180*2**30, 'A1': 180*2**30,
                                                     'A2': 0, 'A3': 192*2**30}[aid]
        if aid in ('A2', 'A3'):
            assert spec['hbf_capacity_bytes_per_gpu'] == 4*2**40
            assert spec['controller_sram_bytes_per_gpu'] == 320*2**20
            assert spec['nand_page_bytes'] == 4096
        if aid == 'A1':
            assert spec['ssd_count_per_gpu'] == 4 and spec['host_dram_cache'] is False
            assert spec['ssd_total_nominal_capacity_bytes_per_gpu'] >= 4*2**40+12*2**30
        f = c['fabric']['spec']
        for k, v in {'endpoints': 8, 'per_endpoint_send_Bps': 450e9,
                     'per_endpoint_receive_Bps': 450e9, 'protocol_efficiency': .9,
                     'message_startup_s_per_stage': 1e-6, 'tensor_parallel_collective': 'ring'}.items():
            assert f[k] == v
        fabrics.add(canonical(f))
        assert c['configuration_sha256'] == hashlib.sha256(canonical(
            {k: v for k, v in c.items() if k != 'configuration_sha256'})).hexdigest()
        tr = c['trace']
        assert (tr['request_count'], tr['input_tokens'], tr['output_tokens']) == EXPECTED[tid]
        assert math.isclose(tr['scale'], EXPECTED[tid][0]/28800, rel_tol=1e-14)
        assert tr['arrival_window_s'] == EXPECTED[tid][0]/4
        if tid in traces:
            assert tr == traces[tid]
        else:
            traces[tid] = tr
        assert c['capability']['state'] == 'pending_review'
        checks.append({'case_id': c['case_id'], 'configuration_sha256': c['configuration_sha256'],
                       'draft_controls_pass': True, 'formal_execution_approved': False})
    assert cells == set(itertools.product(MAP, ('A0','A1','A2','A3'), EXPECTED))
    assert dict(pri) == {1:48, 2:48, 3:32} and len(fabrics) == 1
    assert m['prefix_followup']['state'] == 'required_pending'
    assert m['prefix_followup']['paired_case_count'] == 128

    trace_reports = {}
    for tid, tr in traces.items():
        source_hash, plan_hash = hashlib.sha256(), hashlib.sha256()
        n = in_tokens = out_tokens = 0
        roots, last = {}, -math.inf
        with open(tr['source_file'], 'rb') as fs, open(tr['plan_file'], 'rb') as fp:
            for i, (sline, pline) in enumerate(itertools.zip_longest(fs, fp)):
                assert sline is not None and pline is not None, (tid, 'row count mismatch')
                source_hash.update(sline); plan_hash.update(pline)
                src, row = json.loads(sline), json.loads(pline)
                for k, v in src.items():
                    if k != 'timestamp':
                        assert row[k] == v, (tid, i, k)
                want = (src['timestamp']-tr['source_t0_s'])*tr['scale']
                assert math.isclose(row['timestamp'], want, rel_tol=1e-13, abs_tol=1e-9)
                assert row['source_timestamp'] == src['timestamp'] and row['source_index'] == i
                assert row['request_id'] == i and row['timestamp'] >= last
                last = row['timestamp']
                chat, parent = src.get('chat_id'), src.get('parent_chat_id')
                # The actual Bailian input uses -1 for a conversation root.
                if parent is not None and str(parent) not in ('', 'None', 'null', '-1'):
                    root = roots.get(str(parent), str(parent))
                else:
                    root = str(chat) if chat is not None else str(i)
                if chat is not None:
                    roots[str(chat)] = root
                assert str(row['session_root_id']) == root, (tid, i, 'root', row['session_root_id'], root)
                n += 1; in_tokens += src['input_length']; out_tokens += src['output_length']
        assert (n,in_tokens,out_tokens) == EXPECTED[tid]
        assert source_hash.hexdigest() == tr['source_sha256']
        assert plan_hash.hexdigest() == tr['plan_sha256']
        trace_reports[tid] = {'rows': n, 'input_tokens': in_tokens, 'output_tokens': out_tokens,
                             'source_sha256': source_hash.hexdigest(), 'plan_sha256': plan_hash.hexdigest(),
                             'all_rows_checked': True, 'fields_time_order_hashes_roots_pass': True}
    result = {'review_type':'independent_raw_source_and_draft_controls',
              'manifest_file_sha256':hashlib.sha256(raw).hexdigest(),
              'manifest_canonical_sha256':hashlib.sha256(canonical(m)).hexdigest(),
              'case_count':len(checks), 'priority_counts':dict(pri), 'case_checks':checks,
              'traces':trace_reports, 'draft_review_passed':True, 'formal_execution_approved':False,
              'pending':['integrated model and architecture implementation', 'runtime profiles and residency ledger',
                         'raw vs canonical manifest hash naming', 'real-loader session/source-time propagation']}
    OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('case_checks','traces')},ensure_ascii=False))


if __name__ == '__main__':
    review()
