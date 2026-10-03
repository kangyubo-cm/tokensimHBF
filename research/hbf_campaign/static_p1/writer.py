"""Bounded time-window telemetry; no token/layer/page trace expansion."""
import json,time,math
from pathlib import Path
from collections import Counter

class CompactWriter:
    def __init__(self,root,window_s=10.0):
        self.root=Path(root);self.window_s=window_s;self.windows={};self.owner_bucket={}
        self.files={n:(self.root/(n+'.jsonl')).open('x') for n in ['requests','dynamic_batch_windows','operator_windows','memory_link_windows','counter_windows','capabilities']}
        self.counts=Counter();self.arrivals={};self.final_ids=set();self.input_tokens=0;self.output_requested=0;self.output_produced=0
        self.steps=0;self.step_output=0;self.latest_counters={};self.last_wall=time.monotonic();self.last_sim=0.0
        self.failures=[];self.resource_kinds=set();self.tensor_classes=set();self.max_workspace={}
    def write(self,name,row):self.files[name].write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    def flush(self,owner=None,before=None):
        for key,row in list(self.windows.items()):
            if owner is None or ((row['replica_id'],row['rank_id'])==owner and row['window']<before):
                self.write(key[0],row);del self.windows[key]
        for key,row in list(self.latest_counters.items()):
            if owner is None or (key==owner and row['window']<before):
                self.write('counter_windows',row);del self.latest_counters[key]
        for f in self.files.values():f.flush()
    def __call__(self,e):
        kind=e['event_type'];p=e['payload'];t=float(e['sim_time_s']);self.last_sim=max(self.last_sim,t);self.counts[kind]+=1
        bucket=int(t//self.window_s)
        owner=(e.get('replica_id'),e.get('rank_id'))
        if kind in ['step','operator','resource','counter']:
            if bucket>self.owner_bucket.get(owner,-1):self.flush(owner,bucket)
            self.owner_bucket[owner]=max(bucket,self.owner_bucket.get(owner,-1))
        common={'time_attribution':'step_start_bucket; step durations may cross bucket boundaries','window':bucket,'sim_time_s':t,'replica_id':owner[0],'rank_id':owner[1]}
        if kind=='request_arrival':
            rid=p['id'];self.arrivals[rid]={k:p.get(k) for k in ['arrival_s','source_arrival_s','requested_input_tokens','requested_output_tokens','session_root_id']}
            self.input_tokens+=p['requested_input_tokens'];self.output_requested+=p['requested_output_tokens']
        elif kind=='request_final':
            rid=p['id']
            if rid in self.final_ids:raise ValueError('duplicate final request')
            self.final_ids.add(rid);row={**self.arrivals[rid],**p}
            if row['status']=='succeeded' and row['produced_output_tokens']!=row['requested_output_tokens']:raise ValueError('request token conservation failed')
            self.output_produced+=int(row.get('produced_output_tokens') or 0)
            if row['status']!='succeeded':self.failures.append({'request_id':rid,'status':row['status'],'reason':row.get('reason')})
            self.write('requests',row)
        elif kind=='step':
            self.steps+=1;produced=int(p.get('produced_output_tokens') or 0);self.step_output+=produced
            key=('dynamic_batch_windows',(bucket,*owner));row=self.windows.setdefault(key,{**common,'steps':0,'service_s':0.0,'batch_time_integral':0.0,'running_sum':0,'running_max':0,'waiting_max':0,'prefill_tokens':0,'decode_tokens':0,'produced_output_tokens':0})
            row['steps']+=1;duration=float(p.get('latency',p.get('latency_s')) or 0);running=int(p.get('running') or 0)
            row['service_s']+=duration;row['batch_time_integral']+=duration*running;row['running_sum']+=running
            row['running_max']=max(row['running_max'],running);row['waiting_max']=max(row['waiting_max'],int(p.get('waiting') or 0))
            row['prefill_tokens']+=int(p.get('prefill_tokens') or 0);row['decode_tokens']+=int(p.get('decode_tokens') or 0);row['produced_output_tokens']+=produced
        elif kind in ['operator','resource']:
            name='operator_windows' if kind=='operator' else 'memory_link_windows'
            group=owner+(p.get('kind'),p.get('phase')) if kind=='operator' else owner+(p.get('resource_kind'),p.get('tensor_class'),p.get('phase'))
            key=(name,(bucket,*group));row=self.windows.setdefault(key,{**common,'kind':p.get('kind'),'resource_kind':p.get('resource_kind'),'tensor_class':p.get('tensor_class'),'phase':p.get('phase'),'status':p.get('status'),'events':0,'max_occupancy_bytes':None})
            row['events']+=1
            keys=('calls','flops','bytes','weight_bytes','kv_bytes','state_read_bytes','state_write_bytes','activation_bytes','scale_bytes','comm_bytes','engram_bytes','compressor_bytes','indexer_bytes','latency_s') if kind=='operator' else ('logical_read_bytes','logical_write_bytes','physical_read_bytes','physical_write_bytes','queue_wait_s','service_busy_s','exposed_stall_s')
            for k in keys:
                v=p.get(k)
                if isinstance(v,(int,float)) and not isinstance(v,bool):row[k]=(row.get(k) or 0)+v
                elif k not in row:row[k]=None
            v=p.get('occupancy_bytes')
            if v is not None:row['max_occupancy_bytes']=max(row['max_occupancy_bytes'] or 0,v)
            if kind=='resource':
                self.resource_kinds.add(p.get('resource_kind'));self.tensor_classes.add(p.get('tensor_class'))
        elif kind=='counter':
            self.latest_counters[owner]={**common,**p}
        elif kind=='capability':self.write('capabilities',{**common,**p})
        if time.monotonic()-self.last_wall>=30:
            self.progress();self.last_wall=time.monotonic()
    def progress(self):
        from .common import atomic
        atomic(self.root/'progress.json',{'phase':'simulating','sim_time_s':self.last_sim,'arrived_requests':len(self.arrivals),'succeeded_requests':len(self.final_ids)-len(self.failures),'produced_output_tokens':self.step_output,'steps':self.steps,'event_counts':dict(self.counts)})
    def close(self):
        self.flush()
        for f in self.files.values():f.close()
        return {'arrived':len(self.arrivals),'finalized':len(self.final_ids),'input_tokens':self.input_tokens,'requested_output_tokens':self.output_requested,'produced_output_tokens':self.output_produced,'steps':self.steps,'step_output_tokens':self.step_output,'failures':self.failures,'event_counts':dict(self.counts),'resource_kinds':sorted(x for x in self.resource_kinds if x),'tensor_classes':sorted(x for x in self.tensor_classes if x)}
