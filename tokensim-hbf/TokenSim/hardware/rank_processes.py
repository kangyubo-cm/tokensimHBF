"""Exact host-process parallelism with a deterministic shared idle-template coordinator."""
from __future__ import annotations
from .host_fork_gc import start_process, enable_child_gc
import ctypes, multiprocessing as mp, os, signal, traceback, types, pickle
from multiprocessing.connection import wait
from collections import OrderedDict, deque
from TokenSim.hardware.memory_fabric import CacheEntry
from TokenSim.hardware.hybrid_moe_memory import HybridMoeMemorySystem
from TokenSim.hardware.dense_attention_memory import DenseAttentionMemorySystem
from TokenSim.moe.routing import StepRouteTable, StepRouteHistogramCache

STATIC_FIELDS=('id','prefill_len','block_size','hash_ids','output_hash_ids')
DYNAMIC_FIELDS=('num_computed_tokens','step_tokens','is_prefill','context_len','generation_idx')
CACHE_FIELDS=('capacity_bytes','occupancy_bytes','peak_bytes','hits','misses','dirty_evictions','removed_entries','removed_bytes')

def _inspect(memory,rank,include_entries=True):
    snap=memory.snapshot();f=memory.fabric
    return {'snapshot':snap,'stats':dict(memory.stats),
            'ledger':memory.residency_ledger(rank),
            'caches':[{'values':{k:getattr(c,k) for k in CACHE_FIELDS},
                       **({'entries':[(key,e.bytes,e.dirty) for key,e in c.entries.items()]} if include_entries else {})} for c in memory.caches],
            'fabric':{'mode':'rankproc_sharedpool_exact_v1','static_queue0':f.static_queue0,'lazy':f.lazy,
                      'queue0_calls':f.static_queue0_calls,'barrier_wait_s':f.static_queue0_barrier_wait_s,
                      'memo_entries':len(f._effects),'memo_limit':f._effect_limit,
                      'idle_template_hits':f.template_hit_count,'idle_template_misses':f.template_miss_count,
                      'periodic_units':f.periodic_unit_count},
            'cpu':{k:getattr(memory,k) for k in ['_cpu_cache_batches','_cpu_kv_batches','_compiled_wave_hits','_compiled_wave_misses']},
            'pid':os.getpid(),'threads':int(next(l.split()[1] for l in open('/proc/self/status') if l.startswith('Threads:')))}

class _PoolProxy:
    __slots__=('pipe','rank','step','local')
    def __init__(self,pipe,rank):
        self.pipe=pipe;self.rank=rank;self.step=-1
        if os.environ.get("TOKENSIM_HOST_TEMPLATE_STORE", "disk") == "memory":
            self.local={}
        else:
            from TokenSim.hardware.host_template_store import HostTemplateStore
            self.local=HostTemplateStore()
    def begin(self,step):
        self.step=step;self.pipe.send(('begin',step))
    def get(self,structure_id,key):
        identity=(structure_id,key);has_local=identity in self.local
        self.pipe.send(('get',self.step,structure_id,key,has_local))
        kind,payload=self.pipe.recv()
        if kind=='hit_local':
            return self.local[identity]
        if kind=='hit':
            self.local[identity]=payload
            return payload
        if kind=='miss': return None
        raise RuntimeError('shared pool protocol: '+str((kind,payload)))
    def put(self,structure_id,key,template):
        identity=(structure_id,key);self.local[identity]=template
        self.pipe.send(('put',self.step,structure_id,key,template))
        kind,payload=self.pipe.recv()
        if kind!='ok': raise RuntimeError('shared pool put failed: '+str((kind,payload)))
    def done(self):
        self.pipe.send(('done',self.step))

def _pool_coordinator(pool,pipes,rank_order,parent_pid):
    enable_child_gc()
    ctypes.CDLL(None).prctl(1,signal.SIGTERM,0,0,0)
    if os.getppid()!=parent_pid: os._exit(1)
    rank_order=tuple(rank_order); idx=0; current_step=0
    pending={rank:deque() for rank in rank_order}
    reverse={pipe:rank for rank,pipe in pipes.items()}
    active=list(reverse)
    try:
        while active:
            for pipe in wait(active,timeout=30):
                rank=reverse[pipe]
                try: pending[rank].append(pipe.recv())
                except EOFError:
                    active.remove(pipe)
            progressed=True
            while progressed and active:
                progressed=False
                expected=rank_order[idx]
                q=pending[expected]
                while q:
                    msg=q[0]; typ=msg[0]
                    if typ=='close':
                        q.popleft();progressed=True
                        # A close is only legal after the simulation has stopped.
                        pipes[expected].send(('ok',None))
                        break
                    step=msg[1]
                    if step<current_step:
                        raise RuntimeError(f'pool step regressed rank={expected}: {step} < {current_step}')
                    if step>current_step:
                        break
                    q.popleft();progressed=True
                    if typ=='begin':
                        continue
                    if typ=='get':
                        _,_,sid,key,has_local=msg
                        template=pool.get(sid,key)
                        if template is None:
                            pipes[expected].send(('miss',None))
                        elif has_local:
                            pipes[expected].send(('hit_local',None))
                        else:
                            pipes[expected].send(('hit',template))
                    elif typ=='put':
                        _,_,sid,key,template=msg
                        pool.put(sid,key,template);pipes[expected].send(('ok',None))
                    elif typ=='done':
                        idx+=1
                        if idx==len(rank_order):
                            idx=0;current_step+=1
                        break
                    else:
                        raise RuntimeError('unknown pool op '+repr(typ))
    except BaseException:
        tb=traceback.format_exc()
        for pipe in pipes.values():
            try: pipe.send(('error',tb))
            except Exception: pass
    finally:
        for pipe in pipes.values():
            try: pipe.close()
            except Exception: pass

def _child(memory,rank,pipe,pool_pipe,cpu,parent_pid):
    enable_child_gc()
    ctypes.CDLL(None).prctl(1,signal.SIGTERM,0,0,0)
    if os.getppid()!=parent_pid:os._exit(1)
    if cpu is not None:os.sched_setaffinity(0,{cpu})
    pool_proxy=None
    fabric=getattr(memory,'fabric',None)
    if pool_pipe is not None and fabric is not None and getattr(fabric,'_shared_idle_template_pool',None) is not None:
        pool_proxy=_PoolProxy(pool_pipe,rank)
        fabric._shared_idle_template_pool=pool_proxy
    known={}
    try:
        while True:
            message=pickle.loads(pipe.recv_bytes());command=message[0]
            if command=='close':break
            if command=='step':
                step_seq,descriptors,start,baseline,kwargs,table=message[1:];requests=[]
                if pool_proxy is not None: pool_proxy.begin(step_seq)
                for identity,static,dynamic in descriptors:
                    if static is not None:known[identity]=types.SimpleNamespace(**static)
                    req=known[identity]
                    for key,value in zip(DYNAMIC_FIELDS,dynamic):setattr(req,key,value)
                    requests.append(req)
                if isinstance(memory,DenseAttentionMemorySystem):
                    result=memory.process_step(requests,start,baseline,**kwargs)
                else:
                    if table is None:
                        model=memory.model;route=model.moe.routing
                        table=StepRouteTable(seed=route.seed,experts=model.moe.num_experts,
                            top_k=model.moe.num_experts_per_tok,
                            segments=[(q.id,q.num_computed_tokens,q.step_tokens) for q in requests],
                            layers=model.moe.moe_layer_indices(model.num_layers))
                    cache=StepRouteHistogramCache();cache.install_table(table);previous=memory.router.step_cache
                    memory.router.step_cache=cache
                    try:result=memory.process_step(requests,start,baseline,**kwargs)
                    finally:memory.router.step_cache=previous;cache.clear()
                memory.prefix_active_requests.update(q.id for q in requests)
                if pool_proxy is not None: pool_proxy.done()
                pipe.send(('ok',result))
            elif command=='release':
                identity=message[1];memory.release_request(identity);known.pop(identity,None);pipe.send(('ok',None))
            elif command=='inspect':pipe.send(('ok',_inspect(memory,rank,message[1] if len(message)>1 else True)))
            else:raise ValueError('unknown memory process command')
    except EOFError:pass
    except BaseException:
        try:pipe.send(('error',traceback.format_exc()))
        except (BrokenPipeError,EOFError):pass
    finally:
        pipe.close()
        if pool_proxy is not None and hasattr(pool_proxy.local, "close"):
            pool_proxy.local.close()
        if pool_pipe is not None:
            try:pool_pipe.close()
            except Exception:pass

class RankProcesses:
    def __init__(self,engine,ranks=None,cpus=None):
        self.engine=engine;self.workers={w.global_rank:w for w in engine.workers if ranks is None or w.global_rank in ranks}
        self.actors={};self.known={rank:set() for rank in self.workers};self.closed=False;self.original={};self.views={};self.step_seq=0
        for w in self.workers.values():
            if not isinstance(w.memory_system,HybridMoeMemorySystem) or w.cache_config.prefix_caching:
                raise ValueError('rank host parallelism requires prefix-off hybrid memory')
            if (not isinstance(w.memory_system,DenseAttentionMemorySystem)
                    and w.model_spec.moe.routing.synthetic_mode!='token_layer_uniform'):
                raise ValueError('unsupported routing for rank process')
            if w.memory_system._compiled_frame is not None or w.memory_system.stats['steps']:
                raise ValueError('attach rank processes before the first simulation step')
        context=mp.get_context('fork');parent=os.getpid();rank_order=tuple(self.workers)
        shared_pool=None
        for w in self.workers.values():
            candidate=getattr(w.memory_system.fabric,'_shared_idle_template_pool',None)
            if candidate is not None:
                if shared_pool is None:shared_pool=candidate
                elif candidate is not shared_pool:raise ValueError('rank fabrics do not share one idle template pool')
        pool_child={};pool_coord={};self.pool_process=None
        if shared_pool is not None:
            for rank in rank_order:
                coord,child=context.Pipe();pool_coord[rank]=coord;pool_child[rank]=child
            self.pool_process=context.Process(target=_pool_coordinator,args=(shared_pool,pool_coord,rank_order,parent),daemon=True)
            start_process(self.pool_process)
            for p in pool_coord.values():p.close()
        try:
            for i,(rank,w) in enumerate(self.workers.items()):
                main,child=context.Pipe();cpu=None if cpus is None else cpus[i%len(cpus)]
                process=context.Process(target=_child,args=(w.memory_system,rank,child,pool_child.get(rank),cpu,parent),daemon=True)
                start_process(process);child.close()
                if rank in pool_child:pool_child[rank].close()
                self.actors[rank]=(process,main)
            for rank,w in self.workers.items():
                m=w.memory_system;self.original[rank]=(m.snapshot,m.release_request,m.residency_ledger)
                m.snapshot=lambda rank=rank:self.snapshot(rank)
                m.release_request=lambda identity,rank=rank:self.release(rank,identity)
                m.residency_ledger=lambda requested_rank,rank=rank:self.inspect(rank)['ledger']
            engine.host_memory_executor=self
        except BaseException:self.close();raise

    def owns(self,peers):return all(w.global_rank in self.actors for w in peers)
    def _receive(self,rank):
        process,pipe=self.actors[rank]
        while True:
            ready=wait([pipe,process.sentinel],timeout=30)
            if pipe in ready:
                kind,result=pipe.recv()
                if kind!='ok':raise RuntimeError('rank '+str(rank)+' failed:\n'+result)
                return result
            if process.sentinel in ready:raise RuntimeError(f'rank {rank} process exited ({process.exitcode})')
    def _send(self,rank,message):
        if self.closed:raise RuntimeError('rank executor closed')
        self.actors[rank][1].send_bytes(pickle.dumps(message,protocol=pickle.HIGHEST_PROTOCOL))
    def process_steps(self,peers,requests,ready,baseline,kwargs,route_table=None):
        ranks=[w.global_rank for w in peers];reference=self.known[ranks[0]]
        if any(self.known[rank] != reference for rank in ranks[1:]):raise RuntimeError('rank process request-known sets diverged')
        descriptors=[];newly=[]
        for q in requests:
            static=None
            if q.id not in reference:static={k:getattr(q,k) for k in STATIC_FIELDS};newly.append(q.id)
            descriptors.append((q.id,static,tuple(getattr(q,k) for k in DYNAMIC_FIELDS)))
        for rank in ranks:self.known[rank].update(newly)
        payload=pickle.dumps(('step',self.step_seq,descriptors,ready,baseline,kwargs,None),protocol=pickle.HIGHEST_PROTOCOL)
        self.step_seq+=1
        for rank in ranks:
            self.views.pop(rank,None);self.actors[rank][1].send_bytes(payload)
        return [(w,self._receive(w.global_rank)) for w in peers]
    def release(self,rank,identity):
        self._send(rank,('release',identity));self._receive(rank);self.known[rank].discard(identity);self.views.pop(rank,None)
        self.workers[rank].memory_system.prefix_active_requests.discard(identity)
    def inspect(self,rank,include_entries=True):
        if (rank not in self.views or include_entries
                and any('entries' not in c for c in self.views[rank]['caches'])):
            self._send(rank,('inspect',include_entries));view=self._receive(rank)
            if view['threads']!=1:raise RuntimeError('memory child has multiple OS threads')
            self.views[rank]=view
        return self.views[rank]
    def snapshot(self,rank):
        view=self.inspect(rank,include_entries=False);m=self.workers[rank].memory_system
        m.stats.clear();m.stats.update(view['stats'])
        m.near_occupancy_peak_bytes_per_stack[:]=view['snapshot']['near_occupancy_peak_bytes_per_stack']
        for cache,data in zip(m.caches,view['caches']):
            for key,value in data['values'].items():setattr(cache,key,value)
            if 'entries' in data:
                cache.entries=OrderedDict((key,CacheEntry(key,size,dirty)) for key,size,dirty in data['entries'])
        for key,value in view['cpu'].items():setattr(m,key,value)
        m._host_fabric_view=view['fabric']
        return view['snapshot']
    def close(self):
        if self.closed:return
        for rank,(process,pipe) in self.actors.items():
            if process.is_alive():
                try:self._send(rank,('close',))
                except Exception:pass
        for process,pipe in self.actors.values():
            process.join(2)
            if process.is_alive():process.terminate();process.join(2)
            pipe.close()
        if self.pool_process is not None:
            self.pool_process.join(2)
            if self.pool_process.is_alive():self.pool_process.terminate();self.pool_process.join(2)
        self.closed=True
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
