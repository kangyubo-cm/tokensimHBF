"""Partition by the existing stable DP policy, retaining the full source clock."""
import hashlib,json

def rank_of(identity,dp):return int.from_bytes(hashlib.sha256(str(identity).encode('utf-8')).digest()[:8],'big')%dp

def request_rank(req,dp):
    value=req.session_root_id
    if value is None or value=='':value=req.chat_id
    if value is None or value=='':value=req.id
    return rank_of(value,dp)

def ids_digest(ids):return hashlib.sha256(json.dumps(sorted(ids),separators=(',',':')).encode()).hexdigest()

def partition_plan(path,dp,limit=None):
    parts=[{'request_count':0,'input_tokens':0,'output_tokens':0,'ids':[]} for _ in range(dp)]
    with open(path) as f:
        for i,line in enumerate(f):
            if limit is not None and i>=limit:break
            row=json.loads(line);identity=row.get('session_root_id')
            if identity is None or identity=='':identity=row.get('chat_id')
            rid=row.get('request_id',i)
            if identity is None or identity=='':identity=rid
            part=parts[rank_of(identity,dp)]
            part['request_count']+=1;part['input_tokens']+=row['input_length'];part['output_tokens']+=row['output_length'];part['ids'].append(rid)
    for part in parts:part['request_ids_sha256']=ids_digest(part.pop('ids'))
    return parts

class ShardSource:
    def __init__(self,original,sink,rank,dp,expected):
        self.original=original;self.sink=sink;self.rank=rank;self.dp=dp;self.expected=expected;self.selected_ids=set()
    def source(self,env,engine,requests,qps,distribution):
        if distribution=='burst' or any(q.arrival_timestamp is None for q in requests):raise ValueError('DP shards require original absolute arrival timestamps')
        selected=[q for q in requests if request_rank(q,self.dp)==self.rank]
        observed={'request_count':len(selected),'input_tokens':sum(q.prefill_len for q in selected),'output_tokens':sum(q.decode_len for q in selected),'request_ids_sha256':ids_digest([q.id for q in selected])}
        if observed!=self.expected:raise ValueError('DP partition differs from approved source index')
        self.selected_ids={q.id for q in selected}
        dispatch=engine._dispatch_to_prefill_worker
        def scoped(batch):
            if not batch:return
            if request_rank(batch[0],self.dp)==self.rank:return dispatch(batch)
            # Keep the global source/engine admission ordering and placement
            # bookkeeping; only independent unowned GPU execution is omitted.
            engine.prefill_workers.select_prefill_worker(batch[0])
        engine._dispatch_to_prefill_worker=scoped
        return self.original(env,engine,requests,qps,distribution)
    def __call__(self,event):
        if event['event_type'] in ['request_arrival','request_final']:
            if event['payload']['id'] not in self.selected_ids:return
        elif event.get('replica_id')!=self.rank:return
        self.sink(event)
