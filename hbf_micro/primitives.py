"""Parameterized semantic memory fixtures, NOT calibrated full-model kernel traces."""
from dataclasses import dataclass, field
from .interfaces import MemoryOp, Operation, HandoffBundle, StateRef

@dataclass(frozen=True)
class PrimitiveShape:
    hidden: int
    state_heads: int
    key_dim: int
    value_dim: int
    conv_width: int
    kv_heads: int
    head_dim: int
    latent_dim: int
    index_dim: int
    weight_bytes: int
    activation_bytes: int = 2
    state_element_bytes: int = 4
    kv_element_bytes: int = 2
    index_element_bytes: int = 2
    index_block_tokens: int = 4
    selected_token_budget: int = 2048
    shape_source: str = "explicit_research_fixture_not_model_checkpoint"
    activation_precision: str = "bf16"
    state_precision: str = "fp32"
    kv_precision: str = "bf16"
    index_precision: str = "bf16"
    weight_precision: str = "bf16"
    kv_value_dim: int | None = None
    state_key_heads: int | None = None
    conv_storage_slots: int | None = None

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for k,v in self.__dict__.items()
               if k != "shape_source" and not k.endswith("precision") and v is not None):
            raise ValueError("primitive dimensions must be explicit positive integers")

    @property
    def state_bytes(self):
        return self.state_heads * self.key_dim * self.value_dim * self.state_element_bytes

    @property
    def conv_bytes(self):
        return (2*(self.state_key_heads or self.state_heads)*self.key_dim+self.state_heads*self.value_dim) * (self.conv_storage_slots if self.conv_storage_slots is not None else self.conv_width-1) * self.activation_bytes

    @property
    def qsa_kv_bytes_per_token(self):
        return self.kv_heads * (self.head_dim + (self.kv_value_dim or self.head_dim)) * self.kv_element_bytes

@dataclass
class PrimitiveTrace:
    operations: list[MemoryOp]
    initial_objects: dict[str, int]
    state_refs: list[StateRef] = field(default_factory=list)
    not_modeled: tuple[str,...] = ("GPU_compute_timing", "kernel_scratch_materialization", "tier_placement")
    scope: str = "semantic_traffic_fixture_not_full_model_prediction"
    initial_versions: dict[str,int] = field(default_factory=dict)
    compute_formulation: dict = field(default_factory=dict)


def _op(cid, req, phase, layer, kind, objtype, obj, action, size, *, offset=0,
        deps=(), version=None, boundary=None, metadata=None):
    return MemoryOp(0.0, str(req), phase, layer, kind, objtype, action, obj, offset, size,
                    "explicit_shape_bytes", 0, cid, tuple(deps), version, boundary,
                    metadata=metadata or {})


def recurrent_prefill(shape, *, request_id="r0", layer_id=0, kind="kda", tokens=8,
                      chunk_tokens=4, resume_boundary=0):
    if kind not in {"kda","gdn"} or tokens<=0 or chunk_tokens<=0:
        raise ValueError("invalid recurrent prefill fixture")
    base=f"r/{request_id}/L{layer_id}";weight=f"model/L{layer_id}/{kind}/weights"
    input_id=base+"/input";state=base+"/state";conv=base+"/conv"
    initial={weight:shape.weight_bytes,input_id:tokens*shape.hidden*shape.activation_bytes}
    ops=[_op(base+":weights",request_id,"prefill",layer_id,kind,"weight",weight,Operation.READ,shape.weight_bytes)]
    deps=[ops[-1].op_id]
    if resume_boundary:
        initial[state]=shape.state_bytes
        if shape.conv_bytes:initial[conv]=shape.conv_bytes
        for name,size,role in [(state,shape.state_bytes,"recurrent_state"),(conv,shape.conv_bytes,"convolution_state")]:
            if size:
                ops.append(_op(base+":restore:"+role,request_id,"prefill",layer_id,kind,role,name,Operation.READ,size,deps=deps,version=resume_boundary,boundary=resume_boundary));deps=[ops[-1].op_id]
    for begin in range(0,tokens,chunk_tokens):
        count=min(chunk_tokens,tokens-begin)
        ops.append(_op(base+f":chunk:{begin}",request_id,"prefill",layer_id,kind,"activation",input_id,Operation.READ,count*shape.hidden*shape.activation_bytes,offset=begin*shape.hidden*shape.activation_bytes,deps=deps,
            metadata={"chunk_recurrence":True,"no_token_KV_materialization":True,"state_residency_assumption":"resident_across_chunks"}))
        deps=[ops[-1].op_id]
    boundary=resume_boundary+tokens;refs=[]
    for name,size,role in [(state,shape.state_bytes,"recurrent_state"),(conv,shape.conv_bytes,"convolution_state")]:
        if size:
            cid=base+":final:"+role;ops.append(_op(cid,request_id,"prefill",layer_id,kind,role,name,Operation.WRITE,size,deps=deps,version=boundary,boundary=boundary))
            refs.append(StateRef(name,boundary,boundary,size,"FP32_state_or_explicit_conv_dtype",cid,role,"head_contiguous"))
    out=base+"/output";ops.append(_op(base+":output",request_id,"prefill",layer_id,kind,"activation",out,Operation.WRITE,tokens*shape.hidden*shape.activation_bytes,deps=deps,boundary=boundary))
    trace=PrimitiveTrace(ops,initial,refs,initial_versions={k:resume_boundary for k in (state,conv) if k in initial})
    trace.compute_formulation={"kind":"chunkwise_parallel_delta_rule","intra_chunk":"parallel_QK_WY_triangular_solve", "inter_chunk":"state_propagation", "chunk_tokens":chunk_tokens,"chunk_count":(tokens+chunk_tokens-1)//chunk_tokens,"decode_recurrence_unrolled":False,"GPU_kernel_timing":"not_modeled_in_memory_trace"}
    return trace


def recurrent_decode(shape, *, request_id="r0", layer_id=0, kind="kda", boundary=8,
                      handoff_dependency=None):
    base=f"r/{request_id}/L{layer_id}";ops=[];initial={};deps=([handoff_dependency] if handoff_dependency else [])
    for role,size,suffix in [("recurrent_state",shape.state_bytes,"state"),("convolution_state",shape.conv_bytes,"conv")]:
        if not size:continue
        obj=base+"/"+suffix;initial[obj]=size
        read=_op(base+f":decode:{boundary+1}:read:"+role,request_id,"decode",layer_id,kind,role,obj,Operation.READ,size,deps=deps,version=boundary,boundary=boundary)
        write=_op(base+f":decode:{boundary+1}:write:"+role,request_id,"decode",layer_id,kind,role,obj,Operation.WRITE,size,deps=[read.op_id],version=boundary+1,boundary=boundary+1)
        ops.extend([read,write])
    return PrimitiveTrace(ops,initial,initial_versions={k:boundary for k in initial})


def mla_prefill(shape, *, request_id="r0", layer_id=3, tokens=8):
    # Kimi K3 MLA is NoPE: there is deliberately no extra RoPE-cache term.
    obj=f"r/{request_id}/L{layer_id}/mla_latent";size=tokens*shape.latent_dim*shape.kv_element_bytes
    cid=obj+":prefill-write";op=_op(cid,request_id,"prefill",layer_id,"gated_mla_nope","latent_cache",obj,Operation.WRITE,size,version=tokens,boundary=tokens,
        metadata={"position_encoding":"NoPE","cache_format":"compressed_latent","head_gating_and_projection_weights":"separate_weight_primitives"})
    return PrimitiveTrace([op],{},[StateRef(obj,tokens,tokens,size,"explicit_latent_dtype",cid,"latent_cache","token_latent_contiguous")],
        ("GPU_compute_timing","prefill_attention_read_tile_schedule","projection_and_gate_weight_bytes","tier_placement"))


def mla_decode(shape, *, request_id="r0", layer_id=3, boundary=8):
    obj=f"r/{request_id}/L{layer_id}/mla_latent";bpt=shape.latent_dim*shape.kv_element_bytes
    append=_op(obj+f":append:{boundary+1}",request_id,"decode",layer_id,"gated_mla_nope","latent_cache",obj,Operation.WRITE,bpt,offset=boundary*bpt,version=boundary+1,boundary=boundary+1)
    read=_op(obj+f":read:{boundary+1}",request_id,"decode",layer_id,"gated_mla_nope","latent_cache",obj,Operation.READ,(boundary+1)*bpt,deps=[append.op_id],version=boundary+1,boundary=boundary+1)
    return PrimitiveTrace([append,read],{obj:boundary*bpt},initial_versions={obj:boundary})


def qsa_prefill(shape, *, request_id="r0", layer_id=3, tokens=9):
    root=f"r/{request_id}/L{layer_id}";bpt=shape.qsa_kv_bytes_per_token
    groups=tokens//shape.index_block_tokens;tail=tokens%shape.index_block_tokens
    specs=[("core_kv",tokens*bpt,"kv_cache"),("index_keys",groups*shape.index_dim*shape.index_element_bytes,"indexer_cache"),("index_tail",tail*shape.index_dim*shape.index_element_bytes,"indexer_partial_state")]
    ops=[];refs=[]
    for name,size,role in specs:
        if size:
            obj=root+"/"+name;cid=obj+":prefill-write"
            ops.append(_op(cid,request_id,"prefill",layer_id,"qsa",role,obj,Operation.WRITE,size,version=tokens,boundary=tokens,
                metadata={"index_compression_only":True,"pool_before_partial_RoPE":True}))
            refs.append(StateRef(obj,tokens,tokens,size,"explicit_cache_dtype",cid,role,"logical_token_or_microblock_layout"))
    return PrimitiveTrace(ops,{},refs,("GPU_compute_timing","prefill_query_selection_addresses","projection_weight_bytes","tier_placement"))


def qsa_decode_reads(shape, *, request_id="r0", layer_id=3, context_tokens=9,
                     selected_blocks=(), selection_source="explicit_synthetic_fixture"):
    r=shape.index_block_tokens;complete=context_tokens//r
    selected=tuple(selected_blocks)
    if len(set(selected))!=len(selected) or any(type(b) is not int or b<0 or b>=complete for b in selected):
        raise ValueError("QSA may select only distinct complete causal micro-blocks")
    if len(selected)>(shape.selected_token_budget+r-1)//r:
        raise ValueError("QSA block selection exceeds token budget")
    root=f"r/{request_id}/L{layer_id}";kv=root+"/core_kv";index=root+"/index_keys";bpt=shape.qsa_kv_bytes_per_token;ops=[]
    if complete:
        ops.append(_op(index+f":score-read:{context_tokens}",request_id,"decode",layer_id,"qsa","indexer_cache",index,Operation.READ,complete*shape.index_dim*shape.index_element_bytes,boundary=context_tokens))
    deps=[x.op_id for x in ops]
    remaining=shape.selected_token_budget
    for block in selected:
        take=min(r,remaining);remaining-=take
        ops.append(_op(kv+f":q{context_tokens}:block:{block}",request_id,"decode",layer_id,"qsa","kv_cache",kv,Operation.READ,take*bpt,offset=block*r*bpt,deps=deps,boundary=context_tokens,metadata={"selection_source":selection_source}))
    tail=context_tokens%r
    if tail:
        ops.append(_op(kv+f":q{context_tokens}:tail",request_id,"decode",layer_id,"qsa","kv_cache",kv,Operation.READ,tail*bpt,offset=complete*r*bpt,deps=deps,boundary=context_tokens,metadata={"mandatory_incomplete_tail":True}))
    initial={kv:context_tokens*bpt}
    if complete: initial[index]=complete*shape.index_dim*shape.index_element_bytes
    return PrimitiveTrace(ops,initial,[],
        ("GPU_compute_timing","real_indexer_scores","tier_placement"))


def layer_boundary(*, request_id, producer_layer, producer_type, consumer_layer,
                   consumer_type, activation_bytes, producer_done, producer_output=None):
    if producer_output is not None:
        if producer_output.object_type != "activation" or producer_output.operation != Operation.WRITE or producer_output.size != activation_bytes:
            raise ValueError("boundary must alias an existing activation output")
        return [_op(producer_output.logical_object_id+f":consume:{consumer_layer}",request_id,"handoff",consumer_layer,consumer_type,"activation",producer_output.logical_object_id,Operation.READ,activation_bytes,deps=[producer_output.op_id])]
    obj=f"r/{request_id}/boundary/{producer_layer}-{consumer_layer}/activation"
    write=_op(obj+":write",request_id,"handoff",producer_layer,producer_type,"activation",obj,Operation.WRITE,activation_bytes,deps=[producer_done])
    read=_op(obj+":read",request_id,"handoff",consumer_layer,consumer_type,"activation",obj,Operation.READ,activation_bytes,deps=[write.op_id])
    return [write,read]   # Never reinterpret recurrent state as the next layer's KV.


def handoff_fence(bundle: HandoffBundle):
    bundle.validate()
    return _op(f"r/{bundle.request_id}:handoff:{bundle.token_boundary}",bundle.request_id,"handoff",-1,"hybrid","state_bundle",f"r/{bundle.request_id}/handoff",Operation.FENCE,0,
               deps=[x.producer_op for x in bundle.objects],boundary=bundle.token_boundary,
               metadata={"all_groups_same_boundary":True,"transfer_policy":"placement_adapter_decides_no_implicit_copy"})


def expert_traffic(*, request_id, layer_id, selected_experts, bytes_per_expert,
                   phase="decode", dependency=(), routing_source="explicit_synthetic_fixture",
                   token_index=0, expert_kind="routed", precision="not_modeled_dtype_bytes_explicit"):
    if expert_kind not in {"routed","shared"}:raise ValueError("unknown expert kind")
    if len(set(selected_experts))!=len(selected_experts):raise ValueError("experts must be distinct within a token's top-k")
    from dataclasses import replace
    return [replace(_op(f"r/{request_id}/L{layer_id}:t{token_index}:{expert_kind}:{e}",request_id,phase,layer_id,"moe","expert_weight",f"model/L{layer_id}/{expert_kind}/expert/{e}",Operation.READ,bytes_per_expert,deps=dependency,metadata={"routing_source":routing_source,"expert_kind":expert_kind}),precision=precision) for e in selected_experts]


def qsa_decode(shape, *, request_id="r0", layer_id=3, boundary=8,
               selected_blocks=(), selection_source="explicit_synthetic_fixture"):
    """One-token update followed by causal indexed reads; isolated input snapshot at boundary."""
    root=f"r/{request_id}/L{layer_id}";kv=root+"/core_kv";index=root+"/index_keys";tailobj=root+"/index_tail"
    r=shape.index_block_tokens;oldtail=boundary%r;new=boundary+1;keybytes=shape.index_dim*shape.index_element_bytes
    initial={kv:boundary*shape.qsa_kv_bytes_per_token}
    if boundary//r:initial[index]=(boundary//r)*keybytes
    if oldtail:initial[tailobj]=oldtail*keybytes
    ops=[_op(kv+f":append:{new}",request_id,"decode",layer_id,"qsa","kv_cache",kv,Operation.WRITE,
             shape.qsa_kv_bytes_per_token,offset=boundary*shape.qsa_kv_bytes_per_token,version=new,boundary=new)]
    deps=[]
    if oldtail:
        read=_op(tailobj+f":read:{boundary}",request_id,"decode",layer_id,"qsa","indexer_partial_state",tailobj,Operation.READ,oldtail*keybytes,version=boundary,boundary=boundary)
        ops.append(read);deps=[read.op_id]
    if new%r==0:
        write=_op(index+f":append:{new}",request_id,"decode",layer_id,"qsa","indexer_cache",index,Operation.WRITE,keybytes,offset=(new//r-1)*keybytes,deps=deps,version=new,boundary=new,
                  metadata={"transform_order":"average_pool_then_RMSNorm_then_partial_RoPE"})
        ops.append(write)
        if oldtail:ops.append(_op(tailobj+f":release:{new}",request_id,"decode",layer_id,"qsa","indexer_partial_state",tailobj,Operation.DISCARD,0,deps=[write.op_id]))
    else:
        ops.append(_op(tailobj+f":update:{new}",request_id,"decode",layer_id,"qsa","indexer_partial_state",tailobj,Operation.WRITE,(new%r)*keybytes,deps=deps,version=new,boundary=new))
    reads=qsa_decode_reads(shape,request_id=request_id,layer_id=layer_id,context_tokens=new,
                           selected_blocks=selected_blocks,selection_source=selection_source)
    from dataclasses import replace
    published=tuple(op.op_id for op in ops if op.operation==Operation.WRITE)
    ops.extend(replace(op,depends_on=tuple(dict.fromkeys((*published,*op.depends_on)))) for op in reads.operations)
    return PrimitiveTrace(ops,initial,not_modeled=reads.not_modeled,
                          initial_versions={k:boundary for k in initial})


def qsa_prefill_with_reads(shape, *, request_id="r0", layer_id=3, tokens=8,
                           selected_blocks_by_query):
    """Causal semantic reference; actual fused-kernel read tiling still needs profiling."""
    if set(selected_blocks_by_query)!=set(range(tokens)):
        raise ValueError("prefill needs explicit selection for each query, including empty early sets")
    trace=qsa_prefill(shape,request_id=request_id,layer_id=layer_id,tokens=tokens)
    published=tuple(op.op_id for op in trace.operations)
    from dataclasses import replace
    for q in range(tokens):
        reads=qsa_decode_reads(shape,request_id=request_id,layer_id=layer_id,context_tokens=q+1,
                               selected_blocks=selected_blocks_by_query[q])
        trace.operations.extend(replace(op,phase="prefill",depends_on=tuple(dict.fromkeys((*published,*op.depends_on)))) for op in reads.operations)
    trace.not_modeled=("GPU_compute_timing","actual_fused_kernel_read_tiling","projection_weight_bytes","tier_placement")
    return trace


# These defaults describe the explicit tiny fixture, not checkpoint dtypes.
# Real adapters must supply checkpoint-backed precisions with their byte geometry.
def _with_precisions(function):
    from functools import wraps
    from dataclasses import replace
    @wraps(function)
    def typed(shape, *args, **kwargs):
        trace=function(shape,*args,**kwargs)
        types={"weight":shape.weight_precision,"activation":shape.activation_precision,
               "convolution_state":shape.activation_precision,"recurrent_state":shape.state_precision,
               "kv_cache":shape.kv_precision,"latent_cache":shape.kv_precision,
               "indexer_cache":shape.index_precision,"indexer_partial_state":shape.index_precision}
        trace.operations=[replace(op,precision=types.get(op.object_type,op.precision),
                                  metadata={"shape_source":shape.shape_source, **op.metadata})
                          for op in trace.operations]
        trace.state_refs=[replace(ref,precision=types.get(ref.role,ref.precision)) for ref in trace.state_refs]
        return trace
    return typed

for _name in ("recurrent_prefill","recurrent_decode","mla_prefill","mla_decode",
              "qsa_prefill","qsa_decode_reads","qsa_decode","qsa_prefill_with_reads"):
    globals()[_name]=_with_precisions(globals()[_name])


def mla_prefill_with_reads(shape, *, request_id="r0", layer_id=3, tokens=128, query_tile=64):
    """Causal query-tile reference, not measured FlashAttention tiling."""
    if query_tile<1:raise ValueError("positive query tile required")
    trace=mla_prefill(shape,request_id=request_id,layer_id=layer_id,tokens=tokens)
    publish=trace.operations[0];bpt=shape.latent_dim*shape.kv_element_bytes
    from dataclasses import replace
    for begin in range(0,tokens,query_tile):
        end=min(tokens,begin+query_tile)
        trace.operations.append(replace(_op(publish.op_id+f":querytile:{begin}",request_id,"prefill",layer_id,"gated_mla_nope","latent_cache",publish.logical_object_id,Operation.READ,end*bpt,deps=[publish.op_id],boundary=tokens,metadata={"causal_mask_within_query_tile":True,"query_begin":begin,"query_end":end,"query_tile_assumption":query_tile}),precision=shape.kv_precision))
    trace.not_modeled=("exact_fused_kernel_tile_reuse","GPU_compute_timing","projection_and_gate_weight_bytes","tier_placement")
    return trace
