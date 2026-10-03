"""Fast semantic memory backend; memory costs replace, never stack on old HBF costs."""
from functools import lru_cache
from pathlib import Path
import json,math
from .models import load_model
from .service import ServiceTable,ServiceQuery
from .gc_service import FastGC

def _floor_sum(n):
    q,r=divmod(n,4);return 2*q*(q-1)+q*(r+1)

def _tail_sum(n):
    q,r=divmod(n,4);return 6*q+r*(r+1)//2

def _selected_sum(n):
    k=2048
    if n<=k:return n*(n+1)//2
    return k*(k+1)//2+(n-k)*k+_tail_sum(n)-_tail_sum(k)

class FastHybridBackend:
    def __init__(self,profile,*,communicator=None,model=None):
        path=Path(profile);self.profile=json.loads(path.read_text());p=self.profile
        def local(s):return str((path.parent/s).resolve()) if not Path(s).is_absolute() else s
        self.geometry=load_model(local(p['model_sources']),p['model_id'],p['tp'])
        self.model=model;self.communicator=communicator
        if model is not None and model.model_id != p['system_model_id']:
            raise ValueError('system model and semantic profile identities disagree')
        self.table=ServiceTable(local(p['service_table']),cache_size=p.get('cache_entries',8192))
        self.steps=0;self.last_step={};self.byte_totals={};self.extrapolated_transfers=0;self.component_seconds={}
        self.gc=(FastGC(local(p['gc_service_curve']),p['hbf_capacity_bytes'],self.geometry.total_weight_bytes_per_rank,
                        stacks=p['hbf_stacks'],victim_live_fraction=p['gc_victim_live_fraction_assumption'])
                 if p.get('gc_service_curve') and p['architecture']!='hbm_only' else None)
        self._peak_flops=p['compute_flops_per_s']*p['compute_efficiency_assumption']
        self.arch=p['architecture'];self.policy=p['policy'];self.stacks=p['hbf_stacks']
        # Static weight partition is a simple placement baseline. No invented
        # perfect cache, future routes or unbounded HBM capacity.
        self.hbm_weight_bytes=(min(p['hbm_weight_budget_bytes'],self.geometry.total_weight_bytes_per_rank)
                               if self.arch!='hbf_direct' else 0)
        self.hbm_weight_fraction=self.hbm_weight_bytes/self.geometry.total_weight_bytes_per_rank
        self._weight_cost=lru_cache(maxsize=4096)(self._weight_cost_impl)
        self.not_modeled=['true_expert_routes_and_QSA_indices_from_anonymous_trace',
            'calibrated_GPU_kernel_timing','thermal_coupling','retention_refresh','read_disturb_ECC_retry','actual_GC_victim_distribution_and_per_block_fast_wear',
            'dynamic_HBM_replacement_policy','asynchronous_cross_layer_prefetch_overlap','exact_cross_request_object_layout_in_fast_aggregation','vision_and_MTP','exact_GR_and_AttnRes_kernel_tiling','ngram_CPU_hash_DRAM_random_latency_and_prefetch_overlap','QSA_topk_selection_kernel_latency','quantization_conversion_kernel_latency']

    def _hbf(self,operation,size):
        if size<=0:return 0.0
        q=ServiceQuery(operation,math.ceil(size/self.stacks),self.profile['planes_per_stack'],
                       self.profile['load_skew_assumption'],0.0,0,self.policy)
        value=self.table.query(q)
        if value['status']=='compositional_serial_tiling':self.extrapolated_transfers+=1
        # Table ends at HBF PHY. Package path is charged ONLY here.
        package=size/self.profile['gpu_hbf_link_Bps']
        if self.arch=='gpu_hbm_hbf_cascade':
            package+=size/self.profile['h2f_Bps']+size/self.profile['hbm_base_bridge_Bps']
        return value['latency_s']+package

    def _weight_cost_impl(self,tokens,sampling):
        m=self.geometry
        union=m.experts*(-math.expm1(tokens*math.log1p(-m.topk/m.experts)))
        size=m.fixed_weight_bytes-4*m.vocab*m.hidden/m.tp+union/m.experts*m.routed_weight_bytes+tokens*m.hidden*2/m.tp+(m.vocab*m.hidden*2/m.tp if sampling else 0)
        if self.arch=='hbm_only':return int(size),0,0.0
        resident=int(size*self.hbm_weight_fraction);off=int(size)-resident
        # Repeated layer groups remain sequential; aggregating all layers into
        # one physical transfer would invent cross-layer plane parallelism.
        return resident,off,m.layers*self._hbf('read',math.ceil(off/m.layers))

    def estimate_step_latency(self,requests):
        m=self.geometry;pre=dec=ctx=selected=pr=ppairs=pcache=sample=resume=0
        index_read=index_write=tail_read=tail_write=qsa_prefill_selected=0
        for r in requests:
            n=int(r.step_tokens);before=int(r.num_computed_tokens);after=before+n
            decode=n==1 and int(r.generation_idx)>0 and not getattr(r,'needs_recompute',False)
            if not m.latent_dim:
                index_read+=(after//4 if decode else _floor_sum(after)-_floor_sum(before))*256*m.global_layers
                index_write+=(after//4-before//4)*256*m.global_layers
                tail_read+=(before%4)*256*m.global_layers
                tail_write+=(after%4)*256*m.global_layers
                if not decode:qsa_prefill_selected+=_selected_sum(after)-_selected_sum(before)
            if decode:
                dec+=1;ctx+=after;selected+=min(after//4*4,2048)+after%4;sample+=1
            else:
                pre+=n;pr+=1;resume+=bool(before);ppairs+=n*before+n*(n+1)//2
                chunks,tail=divmod(n,64)
                pcache+=chunks*before+64*chunks*(chunks+1)//2+(before+n if tail else 0)
                if after>=r.context_len:sample+=1
        traffic=dict(m.aggregate(pre,dec,ctx,selected,pr,ppairs,pcache if m.latent_dim else qsa_prefill_selected,sample))
        traffic['state_read']+=resume*(m.state_bytes+m.conv_bytes)
        if not m.latent_dim:
            traffic['global_read']=int((selected+qsa_prefill_selected)*m.kv_bytes_per_token+index_read)
            traffic['global_write']=int((pre+dec)*m.kv_bytes_per_token+index_write)
            traffic['state_read']+=tail_read;traffic['state_write']+=tail_write
            traffic['flops']+=4*index_read
        if not requests:return 0.0
        hbm_weights,hbf_weights,weight_time=self._weight_cost(pre+dec,bool(sample))
        hbm=traffic['activation_and_residual_bytes']+hbm_weights
        read=traffic['state_read']+traffic['global_read'];write=traffic['state_write']+traffic['global_write']
        if self.arch=='hbm_only':
            hbm+=read+write;memory=0.0
        else:
            rec_read=traffic['state_read']-tail_read;rec_write=traffic['state_write']-tail_write
            resident_state=self.profile.get('state_placement')=='hbm_resident_with_HBF_backing_reservation'
            if resident_state:
                if self.profile['max_num_seqs']*(m.state_bytes+m.conv_bytes+m.global_layers*768)>self.profile['hbm_state_budget_bytes']:
                    raise ValueError('fixed-state resident quota is insufficient for configured concurrency')
                hbm+=traffic['state_read']+traffic['state_write']
                read=traffic['global_read'];write=traffic['global_write']
                rec_read=rec_write=tail_read=tail_write=0
            memory=weight_time
            for amount,operation,count in [(rec_read,'read',m.recurrent_layers),(rec_write,'write',m.recurrent_layers),
                    (traffic['global_read']+tail_read,'read',m.global_layers),(traffic['global_write']+tail_write,'write',m.global_layers)]:
                if amount and count:memory+=count*self._hbf(operation,math.ceil(amount/count))
        route_rate=self.profile.get('routed_compute_flops_per_s',self.profile['compute_flops_per_s'])*self.profile['compute_efficiency_assumption']
        compute=(traffic['flops']-traffic['routed_flops'])/self._peak_flops+traffic['routed_flops']/route_rate
        gc_time=0.0
        if self.gc is not None:
            # Per-layer page rounding, not one artificial whole-model page.
            logical_write=write
            programmed=0
            for amount,count in [(rec_write,m.recurrent_layers),(traffic['global_write']+tail_write,m.global_layers)]:
                if amount and count:programmed+=count*math.ceil(amount/count/4096)*4096
            gc_time=self.gc.write(logical_write,programmed)
        gpu=max(compute,hbm/self.profile['hbm_Bps'])
        # Source report puts n-gram tables in host DRAM; explicitly priced
        # PCIe/DRAM transport, not silently counted as free HBF or KV.
        host=traffic['ngram_host_read']/self.profile['host_pcie_Bps']
        comm=(self.communicator.estimate_tp_collective((pre+dec)*m.hidden*2,count=2*m.layers)
              if self.communicator is not None else 0.0)
        total=gpu+memory+gc_time+host+comm+self.profile['step_overhead_s']
        self.steps+=1
        for key,value in {'gpu_roofline':gpu,'hbf_service':memory,'gc_reference':gc_time,'host_ngram_transport':host,'communication':comm,'step_overhead':self.profile['step_overhead_s']}.items():
            self.component_seconds[key]=self.component_seconds.get(key,0.0)+value
        for k,v in traffic.items():
            if k!='flops' and k.endswith(('read','write','bytes')):self.byte_totals[k]=self.byte_totals.get(k,0)+v
        self.last_step={'tokens':pre+dec,'decode_tokens':dec,'prefill_tokens':pre,
            'latency_s':total,'components_us':{'gpu':gpu*1e6,'hbf_service':memory*1e6,'gc_reference':gc_time*1e6,'host_ngram':host*1e6,'communication':comm*1e6},
            'semantic_bytes':{k:v for k,v in traffic.items() if k not in {'flops','routed_flops','chunkwise_prefill_flops','decode_recurrence_flops'}},
            'chunkwise_prefill_flops':traffic['chunkwise_prefill_flops'],'decode_recurrence_flops':traffic['decode_recurrence_flops'],
            'source_status':'analytical_GPU_plus_micro_service_table','not_modeled':self.not_modeled}
        return total

    def describe(self):return {'backend':'hbf_service','model':self.geometry.ledger(),'profile':self.profile,'table_sha256':self.table.sha256,'not_modeled':self.not_modeled}
    def stats_dict(self):return {'steps':self.steps,'component_seconds':self.component_seconds,'bytes':self.byte_totals,'table':self.table.stats(),'operator_shape_cache':self._weight_cost.cache_info()._asdict(),'large_transfer_compositions':self.extrapolated_transfers,'unbounded_logs':False,'gc':self.gc.stats() if self.gc else {'status':'not_modeled_or_HBM_only'},'not_modeled':self.not_modeled}
