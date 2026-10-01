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
from TokenSim.hardware.hybrid_moe_memory import HybridMoeMemorySystem
from TokenSim.hardware.dense_attention_memory import DenseAttentionMemorySystem
from TokenSim.moe.routing import StepRouteTable, StepRouteHistogramCache

STATIC_FIELDS=('id','prefill_len','block_size','hash_ids','output_hash_ids')
DYNAMIC_FIELDS=('num_computed_tokens','step_tokens','is_prefill','context_len','generation_idx')
CACHE_FIELDS=('capacity_bytes','occupancy_bytes','peak_bytes','hits','misses','dirty_evictions','removed_entries','removed_bytes')

def _inspect(memory,rank):
    snap=memory.snapshot();f=memory.fabric
    return {'snapshot':snap,'stats':dict(memory.stats),
            'ledger':memory.residency_ledger(rank),
            'caches':[{'values':{k:getattr(c,k) for k in CACHE_FIELDS},
                       'entries':[(key,e.bytes,e.dirty) for key,e in c.entries.items()]} for c in memory.caches],
            'fabric':{'mode':'original_exact_bulk_idle_memo_static_queue0','static_queue0':f.static_queue0,'lazy':f.lazy,
                      'queue0_calls':f.static_queue0_calls,'barrier_wait_s':f.static_queue0_barrier_wait_s,
                      'memo_entries':len(f._effects),'memo_limit':f._effect_limit,
                      'idle_template_hits':f.template_hit_count,'idle_template_misses':f.template_miss_count,
                      'periodic_units':f.periodic_unit_count},
            'cpu':{k:getattr(memory,k) for k in ['_cpu_cache_batches','_cpu_kv_batches','_compiled_wave_hits','_compiled_wave_misses']},
            'pid':os.getpid(),'threads':int(next(l.split()[1] for l in open('/proc/self/status') if l.startswith('Threads:')))}

def _child(memory,rank,pipe,cpu,parent_pid):
    enable_child_gc()
    # These are our own children; parent death must not leave orphan simulations.
    ctypes.CDLL(None).prctl(1,signal.SIGTERM,0,0,0)
    if os.getppid()!=parent_pid:os._exit(1)
    if cpu is not None:os.sched_setaffinity(0,{cpu})
    # The engine-level shared idle-template pool is host memoization only.
    # A fork cannot preserve its cross-rank LRU order, so detach it and use
    # this rank fabric's exact local template cache instead.
    fabric=getattr(memory,'fabric',None)
    if fabric is not None and getattr(fabric,'_shared_idle_template_pool',None) is not None:
        fabric._shared_idle_template_pool=None
        fabric._shared_idle_structure_id=None
    known={}
    try:
        while True:
            message=pickle.loads(pipe.recv_bytes());command=message[0]
            if command=='close':break
            if command=='step':
                descriptors,start,baseline,kwargs,table=message[1:];requests=[]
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
                pipe.send(('ok',result))
            elif command=='release':
                identity=message[1];memory.release_request(identity);known.pop(identity,None);pipe.send(('ok',None))
            elif command=='inspect':pipe.send(('ok',_inspect(memory,rank)))
            else:raise ValueError('unknown memory process command')
    except EOFError:pass
    except BaseException:
        try:pipe.send(('error',traceback.format_exc()))
        except (BrokenPipeError,EOFError):pass
    finally:pipe.close()

class RankProcesses:
    def __init__(self,engine,ranks=None,cpus=None):
        self.engine=engine;self.workers={w.global_rank:w for w in engine.workers if ranks is None or w.global_rank in ranks}
        self.actors={};self.known={rank:set() for rank in self.workers};self.closed=False;self.original={};self.views={}
        for w in self.workers.values():
            if not isinstance(w.memory_system,HybridMoeMemorySystem) or w.cache_config.prefix_caching:
                raise ValueError('rank host parallelism requires prefix-off hybrid memory')
            if (not isinstance(w.memory_system,DenseAttentionMemorySystem)
                    and w.model_spec.moe.routing.synthetic_mode!='token_layer_uniform'):
                raise ValueError('unsupported routing for rank process')
            if w.memory_system._compiled_frame is not None or w.memory_system.stats['steps']:raise ValueError('attach rank processes before the first simulation step')
        context=mp.get_context('fork');parent=os.getpid()
        try:
            for i,(rank,w) in enumerate(self.workers.items()):
                main,child=context.Pipe();cpu=None if cpus is None else cpus[i%len(cpus)]
                process=context.Process(target=_child,args=(w.memory_system,rank,child,cpu,parent),daemon=True)
                start_process(process);child.close();self.actors[rank]=(process,main)
            # Install after all forks, so children inherit original memory methods.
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
        ranks=[w.global_rank for w in peers]
        reference=self.known[ranks[0]]
        if any(self.known[rank] != reference for rank in ranks[1:]):
            raise RuntimeError('rank process request-known sets diverged')
        descriptors=[]
        newly_known=[]
        for q in requests:
            static=None
            if q.id not in reference:
                static={k:getattr(q,k) for k in STATIC_FIELDS};newly_known.append(q.id)
            descriptors.append((q.id,static,tuple(getattr(q,k) for k in DYNAMIC_FIELDS)))
        for rank in ranks:
            self.known[rank].update(newly_known)
        payload=pickle.dumps(('step',descriptors,ready,baseline,kwargs,None),
                             protocol=pickle.HIGHEST_PROTOCOL)
        for rank in ranks:
            self.views.pop(rank,None)
            self.actors[rank][1].send_bytes(payload)
        return [(w,self._receive(w.global_rank)) for w in peers]

    def release(self,rank,identity):
        self._send(rank,('release',identity));self._receive(rank)
        self.known[rank].discard(identity);self.views.pop(rank,None)
        self.workers[rank].memory_system.prefix_active_requests.discard(identity)

    def inspect(self,rank):
        if rank not in self.views:
            self._send(rank,('inspect',));view=self._receive(rank)
            if view['threads']!=1:raise RuntimeError('memory child has multiple OS threads')
            self.views[rank]=view
        return self.views[rank]

    def snapshot(self,rank):
        # The parent mirror is inspection-only; the child remains the sole
        # owner of that rank's mutable simulation state.
        view=self.inspect(rank);m=self.workers[rank].memory_system
        m.stats.clear();m.stats.update(view['stats'])
        m.near_occupancy_peak_bytes_per_stack[:]=view['snapshot']['near_occupancy_peak_bytes_per_stack']
        for cache,data in zip(m.caches,view['caches']):
            for key,value in data['values'].items():setattr(cache,key,value)
            cache.entries=OrderedDict((key,CacheEntry(key,size,dirty)) for key,size,dirty in data['entries'])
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
        self.closed=True
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
