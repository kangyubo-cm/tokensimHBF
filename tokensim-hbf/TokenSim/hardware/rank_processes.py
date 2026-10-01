"""Exact host-process parallelism for independent TP memory states.

Only prefix-off hybrid uniform-route memory is admitted. This changes where
CPU work executes, never the simulated GPU count, clocks or resource model.
"""
from __future__ import annotations
from .host_fork_gc import start_process, enable_child_gc
import ctypes, multiprocessing as mp, os, signal, traceback, types, pickle
from multiprocessing.connection import wait
from collections import OrderedDict
from TokenSim.hardware.memory_fabric import CacheEntry
from TokenSim.hardware.host_template_catalog import HostTemplateCatalog, HostCatalogKeySet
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
            'fabric':{'mode':'original_exact_bulk_idle_memo_static_queue0','static_queue0':f.static_queue0,'lazy':f.lazy,
                      'queue0_calls':f.static_queue0_calls,'barrier_wait_s':f.static_queue0_barrier_wait_s,
                      'memo_entries':len(f._effects),'memo_limit':f._effect_limit,
                      'idle_template_hits':f.template_hit_count,'idle_template_misses':f.template_miss_count,
                      'periodic_units':f.periodic_unit_count},
            'cpu':{k:getattr(memory,k) for k in ['_cpu_cache_batches','_cpu_kv_batches','_compiled_wave_hits','_compiled_wave_misses']},
            'pid':os.getpid(),'threads':int(next(l.split()[1] for l in open('/proc/self/status') if l.startswith('Threads:')))}

class _RecordingPool:
    def __init__(self, fabric, pool):
        self.fabric=fabric;self.pool=pool;self.idle=False
    def __getattr__(self,key):
        return getattr(self.pool,key)
    def __setattr__(self,key,value):
        if key in {"fabric","pool","idle"}:object.__setattr__(self,key,value)
        else:setattr(self.pool,key,value)
    def get(self, structure, key):
        trace=getattr(self.fabric,"_rank_template_trace",None)
        if trace is not None:trace.append((structure,key,self.idle))
        return self.pool.get(structure,key)
    def put(self, structure, key, template):
        generated=getattr(self.fabric,"_rank_template_generated",None)
        if generated is not None:
            generated.append(((structure,key),(template,self.pool._estimate_bytes(template))))
        self.pool.put(structure,key,template)

def _install_recording(fabric):
    original=fabric._exact_transfer_many
    recorder=_RecordingPool(fabric,fabric._shared_idle_template_pool)
    fabric._shared_idle_template_pool=recorder
    def measured(requests,*,aggregate=False):
        # These calls mirror the original prologue and are idempotent; all
        # transfer scheduling and resource mutations stay in original().
        fabric.materialize()
        candidate=fabric._idle_wave_key(requests) if aggregate and fabric.enable_idle_templates else None
        recorder.idle=candidate is not None and fabric._idle_at(candidate[0])
        return original(requests,aggregate=aggregate)
    fabric._exact_transfer_many=measured

def _child(memory,rank,pipe,cpu,parent_pid,shared_step,shared_capacity):
    enable_child_gc()
    # These are our own children; parent death must not leave orphan simulations.
    ctypes.CDLL(None).prctl(1,signal.SIGTERM,0,0,0)
    if os.getppid()!=parent_pid:os._exit(1)
    if cpu is not None:os.sched_setaffinity(0,{cpu})
    known={}
    initial_pool=memory.fabric._shared_idle_template_pool
    pool_catalog={} if initial_pool is None else HostTemplateCatalog()
    if initial_pool is not None:pool_catalog.update(initial_pool._items)
    if initial_pool is not None:
        known['_pool_seed_keys']=set(initial_pool._items)
        _install_recording(memory.fabric)
    try:
        while True:
            message=pipe.recv();command=message[0]
            if command=='close':break
            if command=='sync_keys':
                keys,used_bytes,new_items=message[1:]
                pool=memory.fabric._shared_idle_template_pool
                if pool is None:raise ValueError('rank process needs shared idle template pool')
                for identity,value in new_items:
                    pool_catalog[identity]=value
                missing=[identity for identity in keys if identity not in pool_catalog]
                if missing:raise ValueError('child template catalog missing canonical keys')
                pool._items=OrderedDict((identity,pool_catalog[identity]) for identity in keys)
                pool.used_bytes=used_bytes
                known['_pool_seed_keys']=set(pool._items)
                pipe.send(('ok',None));continue
            if command=='sync_pool':
                items,used_bytes=message[1:]
                pool=memory.fabric._shared_idle_template_pool
                if pool is None:raise ValueError('rank process needs shared idle template pool')
                pool._items=OrderedDict(items);pool.used_bytes=used_bytes
                known['_pool_seed_keys']=set(pool._items)
                pipe.send(('ok',None));continue
            if command=='sync_delta':
                items=message[1]
                pool=memory.fabric._shared_idle_template_pool
                if pool is None:raise ValueError('rank process needs shared idle template pool')
                for identity,(template,size) in items:
                    if identity in pool._items:continue
                    if len(pool._items)>=pool.max_entries or pool.used_bytes+size>pool.max_bytes:
                        raise ValueError('template delta would require eviction')
                    pool._items[identity]=(template,size);pool.used_bytes+=size
                known['_pool_seed_keys']=set(pool._items)
                pipe.send(('ok',None));continue
            if command in {'step_shared','step'}:
                if command=='step_shared':
                    length=message[1]
                    if length<0 or length>shared_capacity:raise ValueError('invalid shared step length')
                    payload=ctypes.string_at(ctypes.addressof(shared_step),length)
                    descriptors,start,baseline,kwargs,table=pickle.loads(payload)
                else:
                    descriptors,start,baseline,kwargs,table=message[1:]
                requests=[]
                for identity,static,dynamic in descriptors:
                    if static is not None:known[identity]=types.SimpleNamespace(**static)
                    req=known[identity]
                    for key,value in zip(DYNAMIC_FIELDS,dynamic):setattr(req,key,value)
                    requests.append(req)
                memory.fabric._rank_template_trace=[]
                memory.fabric._rank_template_generated=[]
                if isinstance(memory,DenseAttentionMemorySystem):
                    result=memory.process_step(requests,start,baseline,**kwargs)
                else:
                    if table is None:
                        model=memory.model;route=model.moe.routing
                        if route.synthetic_mode!='token_layer_uniform':
                            raise ValueError('non-uniform rank process requires parent route table')
                        table=StepRouteTable(seed=route.seed,experts=model.moe.num_experts,
                            top_k=model.moe.num_experts_per_tok,
                            segments=[(q.id,q.num_computed_tokens,q.step_tokens) for q in requests],
                            layers=model.moe.moe_layer_indices(model.num_layers))
                    cache=StepRouteHistogramCache();cache.install_table(table);previous=memory.router.step_cache
                    memory.router.step_cache=cache
                    try:result=memory.process_step(requests,start,baseline,**kwargs)
                    finally:memory.router.step_cache=previous;cache.clear()
                trace=memory.fabric._rank_template_trace
                generated=memory.fabric._rank_template_generated
                for identity,value in generated:
                    pool_catalog.setdefault(identity,value)
                del memory.fabric._rank_template_trace
                del memory.fabric._rank_template_generated
                memory.prefix_active_requests.update(q.id for q in requests)
                pipe.send(('ok',(result,generated,trace)))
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
        if isinstance(pool_catalog,HostTemplateCatalog):pool_catalog.close()

class RankProcesses:
    def __init__(self,engine,ranks=None,cpus=None):
        self.engine=engine;self.workers={w.global_rank:w for w in engine.workers if ranks is None or w.global_rank in ranks}
        self.local_workers={w.global_rank:w for w in engine.workers if w.global_rank not in self.workers}
        self.actors={};self.known={rank:set() for rank in self.workers};self.closed=False;self.original={};self.views={}
        self.actor_pool_keys={};self.sync_full_count=0;self.sync_delta_count=0;self.sync_delta_items=0
        self.template_catalog=HostTemplateCatalog() if engine.idle_wave_template_pool is not None else {}
        self.actor_catalog_keys={}
        self.shadow_template_counts={
            rank:[
                w.memory_system.fabric.template_hit_count,
                w.memory_system.fabric.template_miss_count,
                w.memory_system.fabric.template_busy_fallback_count,
            ] for rank,w in self.workers.items()
        }
        for w in self.workers.values():
            if not isinstance(w.memory_system,HybridMoeMemorySystem) or w.cache_config.prefix_caching:
                raise ValueError('rank host parallelism requires prefix-off hybrid memory')
            if not isinstance(w.memory_system,DenseAttentionMemorySystem) and w.model_spec.moe.routing.synthetic_mode not in {'token_layer_uniform','token_hash_then_uniform'}:
                raise ValueError('unsupported routing for rank process')
            if w.memory_system._compiled_frame is not None or w.memory_system.stats['steps']:raise ValueError('attach rank processes before the first simulation step')
        self.context=mp.get_context('fork')
        self.parent_pid=os.getpid()
        self.shared_capacity=int(os.environ.get('TOKENSIM_RANK_SHARED_STEP_BYTES',str(64*1024*1024)))
        self.shared_step=self.context.RawArray('B',self.shared_capacity)
        self.cpus=cpus
        self._next_cpu_index=0
        self.started=False
        self.promote_leaders=os.environ.get('TOKENSIM_M5_PROMOTE_LEADERS','0')=='1'
        engine.host_memory_executor=self

    def _start_actors(self):
        if self.started:return
        try:
            for i,(rank,w) in enumerate(self.workers.items()):
                main,child=self.context.Pipe()
                cpu=None if self.cpus is None else self.cpus[i%len(self.cpus)]
                process=self.context.Process(
                    target=_child,
                    args=(w.memory_system,rank,child,cpu,self.parent_pid,self.shared_step,self.shared_capacity),
                    daemon=True,
                )
                start_process(process);child.close();self.actors[rank]=(process,main)
            # Install after all forks, so children inherit the leader-warmed
            # immutable shared template pool and untouched rank-local state.
            for rank,w in self.workers.items():
                m=w.memory_system
                self.original[rank]=(m.snapshot,m.release_request,m.residency_ledger)
                m.snapshot=lambda rank=rank:self.snapshot(rank)
                m.release_request=lambda identity,rank=rank:self.release(rank,identity)
                m.residency_ledger=lambda requested_rank,rank=rank:self.inspect(rank)['ledger']
            pool=self.engine.idle_wave_template_pool
            seed=set() if pool is None else set(pool._items)
            self.actor_pool_keys={rank:set(seed) for rank in self.actors}
            self.actor_catalog_keys={rank:HostCatalogKeySet(seed) for rank in self.actors}
            self._next_cpu_index=len(self.actors)
            self.started=True
        except BaseException:self.close();raise

    def _promote_local(self,w):
        rank=w.global_rank
        if rank not in self.local_workers:return
        m=w.memory_system
        counts=[m.fabric.template_hit_count,m.fabric.template_miss_count,
                m.fabric.template_busy_fallback_count]
        main,child=self.context.Pipe()
        cpu=None if self.cpus is None else self.cpus[self._next_cpu_index%len(self.cpus)]
        self._next_cpu_index+=1
        process=self.context.Process(
            target=_child,args=(m,rank,child,cpu,self.parent_pid,self.shared_step,self.shared_capacity),daemon=True
        )
        start_process(process);child.close()
        self.actors[rank]=(process,main)
        self.workers[rank]=w
        del self.local_workers[rank]
        self.known[rank]=set()
        self.shadow_template_counts[rank]=counts
        pool=self.engine.idle_wave_template_pool
        self.actor_pool_keys[rank]=set() if pool is None else set(pool._items)
        self.original[rank]=(m.snapshot,m.release_request,m.residency_ledger)
        m.snapshot=lambda rank=rank:self.snapshot(rank)
        m.release_request=lambda identity,rank=rank:self.release(rank,identity)
        m.residency_ledger=lambda requested_rank,rank=rank:self.inspect(rank)['ledger']

    def owns(self,peers):return all(
        w.global_rank in self.workers or w.global_rank in self.local_workers for w in peers
    )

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
        self.actors[rank][1].send(message)

    def _catalog_keys(self, rank):
        if rank not in self.actor_catalog_keys:
            self.actor_catalog_keys[rank]=HostCatalogKeySet()
        return self.actor_catalog_keys[rank]

    def process_steps(self,peers,requests,ready,baseline,kwargs,route_table=None):
        results={};local_ran=[]
        # Run local leader(s) first. Besides preserving one reference rank
        # exactly, this populates the engine-shared immutable idle-wave pool.
        for w in peers:
            rank=w.global_rank
            if rank in self.workers:
                continue
            results[rank]=w.memory_system.process_step(
                requests,ready,baseline,**kwargs
            )
            local_ran.append(w)
        pool=self.engine.idle_wave_template_pool
        actor_peers=[w for w in peers if w.global_rank in self.workers]
        first_start=not self.started
        if actor_peers and first_start:
            self._start_actors()
        # Start every actor from the canonical shared-pool state produced by
        # the serial leader prefix.  Full-state sync is validation-first; once
        # the minimal exact leader prefix is known this is replaced by a
        # key/order delta protocol.
        if pool is not None:
            self.template_catalog.update(pool._items)
            if actor_peers and not first_start:
                canonical_keys=list(pool._items)
                seed_bytes=pool.used_bytes
                for w in actor_peers:
                    rank=w.global_rank
                    known_catalog=self._catalog_keys(rank)
                    new_items=[(identity,pool._items[identity])
                               for identity in canonical_keys if identity not in known_catalog]
                    self._send(rank,('sync_keys',canonical_keys,seed_bytes,new_items))
                    known_catalog.update(identity for identity,_ in new_items)
                for w in actor_peers:
                    self._receive(w.global_rank)
        descriptors=[
            (q.id,{k:getattr(q,k) for k in STATIC_FIELDS},
             tuple(getattr(q,k) for k in DYNAMIC_FIELDS))
            for q in requests
        ]
        blob=pickle.dumps((descriptors,ready,baseline,kwargs,route_table),protocol=5)
        if len(blob)>self.shared_capacity:
            raise ValueError(f'rank shared step payload {len(blob)} exceeds capacity {self.shared_capacity}')
        ctypes.memmove(ctypes.addressof(self.shared_step),blob,len(blob))
        def send_step(w):
            rank=w.global_rank
            self.known[rank].update(q.id for q in requests)
            self.views.pop(rank,None)
            self._send(rank,('step_shared',len(blob)))
        def merge_step(w):
            rank=w.global_rank
            result,generated,trace=self._receive(rank)
            if pool is None:
                results[rank]=result
                return
            # Make generated templates available for canonical misses even if
            # the child's private bounded memo evicted them later in the step.
            for identity,value in generated:
                self.template_catalog.setdefault(identity,value)
                self._catalog_keys(rank).add(identity)
            counts=self.shadow_template_counts[rank]
            for structure_id,key,idle in trace:
                identity=(structure_id,key)
                entry=pool._items.get(identity)
                if entry is not None:
                    pool._items.move_to_end(identity)
                    if idle:counts[0]+=1
                    else:counts[2]+=1
                    continue
                if not idle:
                    continue
                counts[1]+=1
                generated_entry=self.template_catalog.get(identity)
                if generated_entry is None:
                    raise ValueError('missing immutable template for canonical M6 miss')
                template,size=generated_entry
                if size>pool.max_bytes:
                    continue
                previous=pool._items.pop(identity,None)
                if previous is not None:
                    pool.used_bytes-=previous[1]
                while (len(pool._items)>=pool.max_entries
                       or pool.used_bytes+size>pool.max_bytes):
                    _,(_,evicted_size)=pool._items.popitem(last=False)
                    pool.used_bytes-=evicted_size
                pool._items[identity]=(template,size)
                pool.used_bytes+=size
            counter=result.get('counter')
            counters=counter.get('counters') if isinstance(counter,dict) else None
            if counters is not None:
                counters['resource_wave_template_hits']=counts[0]
                counters['resource_wave_template_misses']=counts[1]
                counters['resource_wave_busy_fallbacks']=counts[2]
            results[rank]=result
        def sync_one(w):
            rank=w.global_rank
            current_keys=set(pool._items);known_keys=self.actor_pool_keys.get(rank,set())
            if known_keys.issubset(current_keys):
                delta=[(key,value) for key,value in pool._items.items()
                       if key not in known_keys]
                if not delta:return
                self._send(rank,('sync_delta',delta))
                self.sync_delta_count+=1;self.sync_delta_items+=len(delta)
            else:
                self._send(rank,('sync_pool',list(pool._items.items()),pool.used_bytes))
                self.sync_full_count+=1
            self._receive(rank);self.actor_pool_keys[rank]=set(current_keys)
        for w in actor_peers:send_step(w)
        for w in actor_peers:merge_step(w)
        if self.promote_leaders and pool is not None:
            for w in local_ran:
                if w.model_spec.moe.routing.synthetic_mode=='token_hash_then_uniform':
                    self._promote_local(w)
        return [(w,results[w.global_rank]) for w in peers]

    def release(self,rank,identity):
        self._send(rank,('release',identity));self._receive(rank)
        self.known[rank].discard(identity);self.views.pop(rank,None)
        self.workers[rank].memory_system.prefix_active_requests.discard(identity)

    def inspect(self,rank,include_entries=True):
        if rank not in self.views or (include_entries and any('entries'not in c for c in self.views[rank]['caches'])):
            self._send(rank,('inspect',include_entries));view=self._receive(rank)
            if view['threads']!=1:raise RuntimeError('memory child has multiple OS threads')
            counts=self.shadow_template_counts.get(rank)
            if counts is not None:
                snap=view['snapshot']
                snap['resource_wave_template_hits']=counts[0]
                snap['resource_wave_template_misses']=counts[1]
                snap['resource_wave_busy_fallbacks']=counts[2]
                view['fabric']['idle_template_hits']=counts[0]
                view['fabric']['idle_template_misses']=counts[1]
            self.views[rank]=view
        return self.views[rank]

    def snapshot(self,rank):
        # The parent mirror is inspection-only; the child remains the sole
        # owner of that rank's mutable simulation state.
        view=self.inspect(rank,include_entries=False);m=self.workers[rank].memory_system
        m.stats.clear();m.stats.update(view['stats'])
        m.near_occupancy_peak_bytes_per_stack[:]=view['snapshot']['near_occupancy_peak_bytes_per_stack']
        for cache,data in zip(m.caches,view['caches']):
            for key,value in data['values'].items():setattr(cache,key,value)
            if 'entries'in data:cache.entries=OrderedDict((key,CacheEntry(key,size,dirty)) for key,size,dirty in data['entries'])
        for key,value in view['cpu'].items():setattr(m,key,value)
        m._host_fabric_view=view['fabric']
        return view['snapshot']

    def close(self):
        if self.closed:return
        for rank,(process,pipe) in self.actors.items():
            if process.is_alive():
                try:pipe.send(('close',))
                except (BrokenPipeError,EOFError):pass
        for process,pipe in self.actors.values():
            process.join(2)
            if process.is_alive():process.terminate();process.join(2)
            pipe.close()
        if isinstance(self.template_catalog,HostTemplateCatalog):self.template_catalog.close()
        for store in self.actor_catalog_keys.values():
            if isinstance(store,HostCatalogKeySet):store.close()
        self.closed=True
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
