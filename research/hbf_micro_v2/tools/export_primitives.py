import json,sys
from pathlib import Path
from dataclasses import asdict
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from hbf_micro.models import load_model
from hbf_micro.primitives import *
from hbf_micro.interfaces import HandoffBundle
OUT=ROOT/'research/hbf_micro_v2/primitives';OUT.mkdir(exist_ok=True)
index={}
for model_id in ['kimi_k3','qwen38_flash_next']:
    m=load_model(ROOT/'research/hbf_micro_v2/sources',model_id);shape=m.shape()
    recurrent=recurrent_prefill(shape,kind=m.recurrent_kind,tokens=64,chunk_tokens=64)
    global_=mla_prefill_with_reads(shape,tokens=64) if m.latent_dim else qsa_prefill_with_reads(shape,tokens=64,selected_blocks_by_query={i:tuple(range((i+1)//4)) for i in range(64)})
    traces={'recurrent_prefill':recurrent,'recurrent_decode':recurrent_decode(shape,kind=m.recurrent_kind,boundary=64),
            'global_prefill':global_,'global_decode':mla_decode(shape,boundary=64) if m.latent_dim else qsa_decode(shape,boundary=64,selected_blocks=tuple(range(16)))}
    refs=tuple(recurrent.state_refs+global_.state_refs)
    traces['handoff']=PrimitiveTrace([handoff_fence(HandoffBundle('r0',64,refs,tuple(sorted({r.role for r in refs})),tuple(r.object_id for r in refs)))],{})
    for src,dst in [(m.recurrent_kind,m.global_kind),(m.global_kind,m.recurrent_kind)]:
        traces[src+'_to_'+dst]=PrimitiveTrace(layer_boundary(request_id='r0',producer_layer=2,producer_type=src,consumer_layer=3,consumer_type=dst,activation_bytes=64*m.hidden*2,producer_done='external_producer_done'),{})
    traces['moe']=PrimitiveTrace(expert_traffic(request_id='r0',layer_id=3,selected_experts=tuple(range(m.topk)),bytes_per_expert=int(m.expert_parameters*m.routed_stored_bytes_per_parameter/m.tp),precision='mxfp4+ue8m0_group32' if m.latent_dim else 'bf16',routing_source='explicit_synthetic_topk_fixture'),{})
    index[model_id]={}
    for name,trace in traces.items():
        path=OUT/(model_id+'_'+name+'.json')
        path.write_text(json.dumps(asdict(trace),indent=2)+'\n')
        index[model_id][name]={'file':path.name,'operation_count':len(trace.operations),'scope':trace.scope,'not_modeled':trace.not_modeled,'external_dependencies_allowed':name=='handoff' or '_to_' in name}
(OUT/'index.json').write_text(json.dumps(index,indent=2)+'\n')
print(json.dumps({k:len(v) for k,v in index.items()}))
