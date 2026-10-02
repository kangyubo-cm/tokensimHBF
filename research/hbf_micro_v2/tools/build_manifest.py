"""Generate32 locked candidates, never authorize or dispatch formal experiments."""
import json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from hbf_micro.models import load_model
OUT=ROOT/'research/hbf_micro_v2'
MODELS=['kimi_k3','qwen38_flash_next']
ARCHS=['hbm_only','hbf_direct','co_located_hbm_hbf','gpu_hbm_hbf_cascade']
TRACES=['traceA','traceB','coder','thinking']
def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def build():
    ledger={};cases=[]
    for name in MODELS:
        m=load_model(OUT/'sources',name);ledger[name]=m.ledger()
        c=json.loads((OUT/'sources'/('kimi_k3_config.json' if name=='kimi_k3' else 'qwen38_config.json')).read_text())['text_config']
        linear=set(i-1 for i in c['linear_attn_config']['kda_layers']) if name=='kimi_k3' else {i for i,k in enumerate(c['layer_types']) if k=='linear_attention'}
        model={'schema_version':1,'required_latency_backend':'hbf_service','model_id':'phase2-'+name,'hidden_size':m.hidden,'intermediate_size':33792 if name=='kimi_k3' else m.expert_hidden,
               'num_layers':m.layers,'num_attention_heads':96 if name=='kimi_k3' else 24,'num_key_value_heads':96 if name=='kimi_k3' else 2,
               'head_dim':m.head_dim,'vocab_size':m.vocab,'max_position_embeddings':m.max_context,'dtype':'bf16','activation_dtype':'bf16','kv_cache_dtype':'bf16',
               'layer_types':['linear_attention' if i in linear else 'full_attention' for i in range(m.layers)],
               'linear_attention':{'kind':m.recurrent_kind,'num_k_heads':m.key_heads,'num_v_heads':m.value_heads,'head_k_dim':m.key_dim,'head_v_dim':m.value_dim,'conv_kernel':m.conv_width,'conv_state_slots':m.conv_width,'state_dtype':'fp32','chunk_size':64},
               'moe':{'num_experts':m.experts,'num_experts_per_tok':m.topk,'moe_intermediate_size':m.expert_hidden,'num_shared_experts':m.shared_count,'first_k_dense_replace':m.first_dense,'num_moe_layers':m.layers-m.first_dense,'moe_layer_freq':1},
               'weight_components':[{'name':'source-derived-text-stored-weight-ledger','parameters':0,'dtype':'bf16','stored_bytes':int(m.total_weight_bytes_per_rank*m.tp),'tp_partition':'sharded','pp_partition':'sharded','source_id':m.source_revision,'access_pattern':'unclassified','notes':'Capacity ledger; fine access decomposition belongs to hbf_service backend. Small norm/bias tensor accounting remains explicitly unresolved.'}],
               'attention_aux_cache_bytes_per_token':0 if m.latent_dim else 64,'attention_aux_state_bytes_per_layer':0 if m.latent_dim else 768,
               'sources':{'official_config':{'grade':'B','reference':m.source_revision,'notes':'Source-derived text geometry; runtime assumptions in phase2 profile.'}}}
        if m.latent_dim:model.update(kv_lora_rank=512,q_lora_rank=1536,qk_rope_head_dim=64,qk_nope_head_dim=128,v_head_dim=128)
        write(ROOT/f'tokensim-hbf/data/models/phase2-{name}.yaml',model)
        psla=json.loads((ROOT/'tokensim-hbf/data/psla/qwen3.5-35b-a3b.json').read_text());psla.update(name='phase2-'+name,model='phase2-'+name,qps=4)
        write(OUT/'configs'/f'{name}_psla.json',psla)
        for arch in ARCHS:
            device='phase2_b200_'+arch
            cfg={'model_id':name,'system_model_id':'phase2-'+name,'model_sources':'../sources','service_table':'../tables/service_table.json','architecture':arch,'policy':'hbflex_like','tp':8,'prefix_cache':False,
                 'compute_flops_per_s':2.25e15,'routed_compute_flops_per_s':9e15 if m.latent_dim else 2.25e15,'compute_efficiency_assumption':.6,'hbm_Bps':7.7e12 if arch!='hbf_direct' else 1.5e12,
                 'hbm_weight_budget_bytes':144*2**30 if arch!='hbf_direct' else 0,'hbf_stacks':8,'planes_per_stack':512,
                 'load_skew_assumption':1,'gpu_hbf_link_Bps':2e12,'h2f_Bps':2e12,'hbm_base_bridge_Bps':2e12,'host_pcie_Bps':64e9,'step_overhead_s':10e-6,
                 'placement':'static uniformly striped HBM replica of weights; KV/state remain HBF except HBM-only',
                 'source_status':'official model geometry, research device/path/kernel assumptions, micro-sim-derived service',
                 'gc_service_curve':'../tables/gc_service_curve.json','hbf_capacity_bytes':8*512*2**30,'gc_victim_live_fraction_assumption':.25,'max_num_seqs':256,
                 'hbm_state_budget_bytes':16*2**30 if arch in ['co_located_hbm_hbf','gpu_hbm_hbf_cascade'] else 0,
                 'state_placement':'hbm_resident_with_HBF_backing_reservation' if arch in ['co_located_hbm_hbf','gpu_hbm_hbf_cascade'] else 'primary_HBM' if arch=='hbm_only' else 'HBF',
                 'formal_execution_authorized':False,'not_modeled':['real expert routes','real QSA indices','long-run GC/wear in fast path','exact normalization/bias footprint','quantization-specific GPU throughput']}
            write(OUT/'configs'/f'{name}_{arch}.json',cfg)
            raw={'schema_version':1,'device_id':device,'base_device':'b200_sxm','display_name':'Phase2 B200 compute '+arch,
                 'sources':{'phase2-assumption':{'grade':'D','reference':'research/hbf_micro_v2','notes':'Hypothetical storage arrangement, not manufactured hardware'}},
                 'memory':{'kind':'hbm3e' if arch!='hbf_direct' else 'research_fast_buffer','capacity_bytes':193273528320 if arch!='hbf_direct' else 320*2**20,
                           'bandwidth_bytes_per_s':cfg['hbm_Bps'],'reserved_bytes':4169138176 if arch=='hbm_only' else cfg['hbm_weight_budget_bytes']+cfg['hbm_state_budget_bytes']+(4169138176 if arch!='hbf_direct' else 64*2**20)},
                 'interconnect':{'scale_up_link':'common_fabric_v1','scale_up_ports':1}}
            if arch!='hbm_only':
                raw['memory_tiers']={'hbf':{'kind':'nand_hbf','capacity_bytes':8*512*2**30,'bandwidth_bytes_per_s':8*64e9,'access_latency_us':4}}
                raw['placement']={'weights':'hbf','kv_cache':'hbf','linear_state':'hbf'}
            write(ROOT/f'tokensim-hbf/data/devices/{device}.yaml',raw)
            cluster={'num_workers':8,'topology':'common_fabric_v1','networks':{'fabric':'common_fabric_v1'},'parallel_config':{'tensor_parallel_size':8,'pipeline_parallel_size':1,'data_parallel_size':1,'enable_expert_parallel':False},'worker_groups':[{'role':'hybrid','hardware':device,'num_workers':8,'network':'fabric'}]}
            write(OUT/'configs'/f'{arch}_cluster.json',cluster)
            for trace in TRACES:
                plan=Path('/home/kyb/HBFidea/session2/results/plans')/(trace+'_q4_root_v1.jsonl');meta=json.loads(Path(str(plan)+'.meta.json').read_text())
                # Reuse exact existing source/plan identity; verify file once below.
                cases.append({'case_id':f'{name}-{arch}-{trace}','model_id':name,'architecture':arch,'trace':trace,'trace_plan_path':str(plan),'trace_plan_sha256':meta['plan_sha256'],
                    'original_trace_sha256':meta['source_sha256'],'request_count':meta['request_count'],'input_tokens':meta['input_tokens'],'output_tokens':meta['output_tokens'],
                    'full_official_trace':True,'subset':None,'qps_node':4,'arrival_transform':'existing proportional full-trace time scaling, no resampling/no second scaling',
                    'source_model_revision':m.source_revision,'profile':f'configs/{name}_{arch}.json','model_config':f'configs/{name}_psla.json','cluster':f'configs/{arch}_cluster.json',
                    'prefix_cache':False,'tp':8,'gpu':'B200','gpu_count':8,'block_size':16,'max_num_batched_tokens':8192,'max_num_seqs':256,
                    'formal_execution_authorized':False,'status':'candidate_not_released','expected_capacity_failure':arch=='hbm_only' and m.total_weight_bytes_per_rank>193273528320-4169138176})
    for trace in TRACES:
        path=Path('/home/kyb/HBFidea/session2/results/plans')/(trace+'_q4_root_v1.jsonl')
        meta=json.loads(Path(str(path)+'.meta.json').read_text());assert digest(path)==meta['plan_sha256']
    write(OUT/'model_ledger.json',ledger)
    write(OUT/'manifest32.json',{'schema':'hbf-phase2-candidates/1','case_count':32,'formal_execution_authorized':False,'release_owner':'main_session','cases':cases,'blockers':['heldout service failures must be reviewed','fast GC/wear and GPU kernel assumptions must be accepted or refined before scientific release']})
    print(json.dumps({'cases':len(cases),'capacity_infeasible_candidates':sum(x['expected_capacity_failure'] for x in cases),'executed':0}))
if __name__=='__main__':build()
