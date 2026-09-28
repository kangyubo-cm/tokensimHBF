import json,tempfile,unittest,types,hashlib
from pathlib import Path
from research.hbf_campaign.static_p1.dp_partition import request_rank,partition_plan,ids_digest,ShardSource

class DPPartition(unittest.TestCase):
    def test_matches_existing_identity_precedence_including_zero(self):
        for root,chat,rid in [(0,'later',9),(None,'c',9),('',None,9),('root','c',9)]:
            q=types.SimpleNamespace(session_root_id=root,chat_id=chat,id=rid)
            value=root
            if value is None or value=='':value=chat
            if value is None or value=='':value=rid
            expected=int.from_bytes(hashlib.sha256(str(value).encode()).digest()[:8],'big')%4
            self.assertEqual(request_rank(q,4),expected)
    def test_conservation_and_complete_source_clock(self):
        requests=[];rows=[]
        for i in range(24):
            root='session'+str(i//2)
            requests.append(types.SimpleNamespace(id=i,session_root_id=root,chat_id=str(i),prefill_len=i+16,decode_len=i+1,arrival_timestamp=i*.25))
            rows.append({'request_id':i,'session_root_id':root,'chat_id':str(i),'input_length':i+16,'output_length':i+1})
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'trace.jsonl';p.write_text(''.join(json.dumps(q)+'\n' for q in rows));parts=partition_plan(p,4)
        self.assertEqual(sum(p['request_count'] for p in parts),24)
        emitted=set()
        for rank in range(4):
            routed=[];arrivals=[];events=[]
            pool=types.SimpleNamespace(select_prefill_worker=lambda q:None)
            engine=types.SimpleNamespace(prefill_workers=pool,_dispatch_to_prefill_worker=lambda batch:routed.extend(q.id for q in batch))
            def source(env,engine,qs,qps,distribution):
                for q in qs:
                    arrivals.append(q.arrival_timestamp);engine._dispatch_to_prefill_worker([q]);yield q.id
            gate=ShardSource(source,events.append,rank,4,parts[rank])
            self.assertEqual(list(gate.source(None,engine,requests,4,'constant')),list(range(24)))
            self.assertEqual(arrivals,[q.arrival_timestamp for q in requests])
            owned=[q.id for q in requests if request_rank(q,4)==rank]
            self.assertEqual(routed,owned);self.assertFalse(emitted.intersection(owned));emitted.update(owned)
            for q in requests:gate({'event_type':'request_arrival','payload':{'id':q.id}})
            self.assertEqual([e['payload']['id'] for e in events],owned)
        self.assertEqual(emitted,set(range(24)))
