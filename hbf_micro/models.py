"""Source-locked K3/Qwen3.8 text geometry and aggregate semantic traffic.

Counts are derived from official config. Runtime routes, kernel efficiencies,
cache placement, and transport remain explicit research assumptions.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import json,math
from .primitives import PrimitiveShape,recurrent_prefill,recurrent_decode,mla_prefill,mla_decode,qsa_prefill_with_reads,qsa_decode,layer_boundary,expert_traffic

@dataclass(frozen=True)
class ModelGeometry:
    model_id: str
    hidden: int
    layers: int
    recurrent_layers: int
    global_layers: int
    key_heads: int
    value_heads: int
    key_dim: int
    value_dim: int
    conv_width: int
    kv_heads: int
    head_dim: int
    latent_dim: int
    experts: int
    topk: int
    expert_hidden: int
    expert_input: int
    shared_count: int
    vocab: int
    first_dense: int
    max_context: int
    routed_stored_bytes_per_parameter: float
    shared_intermediate: int
    source_revision: str
    tp: int = 8

    @property
    def recurrent_kind(self):return 'kda' if self.model_id=='kimi_k3' else 'gdn'
    @property
    def global_kind(self):return 'gated_mla_nope' if self.model_id=='kimi_k3' else 'qsa'
    @property
    def state_bytes(self):return self.recurrent_layers*math.ceil(self.value_heads/self.tp)*self.key_dim*self.value_dim*4
    @property
    def conv_bytes(self):return self.recurrent_layers*(2*math.ceil(self.key_heads/self.tp)*self.key_dim+math.ceil(self.value_heads/self.tp)*self.value_dim)*self.conv_width*2
    @property
    def kv_bytes_per_token(self):
        return self.global_layers*(self.latent_dim*2 if self.latent_dim else math.ceil(self.kv_heads/self.tp)*2*self.head_dim*2)
    @property
    def index_bytes_per_token(self):return 0 if self.latent_dim else self.global_layers*128*2/4
    @property
    def expert_parameters(self):return 3*self.expert_input*self.expert_hidden
    @property
    def routed_weight_bytes(self):return (self.layers-self.first_dense)*self.experts*self.expert_parameters*self.routed_stored_bytes_per_parameter/self.tp
    @property
    def shared_parameters(self):return 3*self.hidden*self.shared_intermediate*self.shared_count*(self.layers-self.first_dense)
    @property
    def mixer_parameters(self):
        h=self.hidden
        if self.latent_dim:
            kda=5*h*self.value_heads*self.value_dim+h*self.key_dim+self.key_dim*self.value_heads*self.key_dim+h*self.value_heads
            mla=h*1536+1536*96*192+h*576+512*96*256+2*h*96*128
            return self.recurrent_layers*kda+self.global_layers*mla
        recurrent=h*(2*self.key_heads*self.key_dim+3*self.value_heads*self.value_dim+2*self.value_heads)
        global_=h*(3*24*self.head_dim+2*self.kv_heads*self.head_dim)+h*(4+1)*128
        return self.recurrent_layers*recurrent+self.global_layers*global_
    @property
    def router_parameters(self):return (self.layers-self.first_dense)*self.hidden*self.experts
    @property
    def latent_moe_projection_parameters(self):return 2*self.hidden*self.expert_input*(self.layers-self.first_dense) if self.latent_dim else 0
    @property
    def dense_parameters(self):return self.first_dense*3*self.hidden*33792
    @property
    def fixed_weight_bytes(self):
        return (self.mixer_parameters+self.shared_parameters+self.dense_parameters+self.latent_moe_projection_parameters+2*self.vocab*self.hidden)*2/self.tp+self.router_parameters*2
    @property
    def total_weight_bytes_per_rank(self):return self.routed_weight_bytes+self.fixed_weight_bytes

    def shape(self):
        return PrimitiveShape(self.hidden,math.ceil(self.value_heads/self.tp),self.key_dim,self.value_dim,self.conv_width,
            math.ceil(self.kv_heads/self.tp),self.head_dim,self.latent_dim or 1,128,
            max(1,int(self.mixer_parameters*2/self.layers/self.tp)),state_key_heads=math.ceil(self.key_heads/self.tp),conv_storage_slots=self.conv_width,
            shape_source='official_config:'+self.source_revision)

    def ledger(self):
        return {'model':self.model_id,'source_revision':self.source_revision,'tp':self.tp,
                'stored_weights_per_rank':self.total_weight_bytes_per_rank,'recurrent_state_per_request_per_rank':self.state_bytes,
                'conv_per_request_per_rank':self.conv_bytes,'global_cache_per_token_per_rank':self.kv_bytes_per_token,
                'index_per_token_per_rank':self.index_bytes_per_token,
                'precision':'K3 routed MXFP4+1 scale byte/32; non-expert BF16' if self.latent_dim else 'Qwen official BF16 checkpoint',
                'not_modeled':['vision','MTP','exact_small_norm_and_bias_parameter_ledger','device_calibrated_kernel_latency'],
                'router_placement':'replicated_per_TP_rank_reference',
                'ngram_table_placement':'host_DRAM' if not self.latent_dim else 'not_applicable'}

    @lru_cache(maxsize=4096)
    def aggregate(self,prefill_tokens,decode_tokens,context_sum,decode_selected_sum,prefill_requests=0,prefill_pairs=0,prefill_cache_read_tokens=0,sampling=0):
        """O(number of tensor classes), never O(pages), no per-token recurrence in prefill."""
        tokens=prefill_tokens+decode_tokens
        active_experts=self.experts*(-math.expm1(tokens*math.log1p(-self.topk/self.experts))) if tokens else 0
        read_weights=self.fixed_weight_bytes - 2*self.vocab*self.hidden*2/self.tp + active_experts/self.experts*self.routed_weight_bytes + tokens*self.hidden*2/self.tp + (self.vocab*self.hidden*2/self.tp if sampling else 0)
        state_io=decode_tokens*(self.state_bytes+self.conv_bytes)
        # Prefill chunks publish one final state per participating request;
        # caller adds that quantity using actual request count, not token count.
        kvread=((context_sum+prefill_cache_read_tokens)*self.kv_bytes_per_token if self.latent_dim else (decode_selected_sum+prefill_cache_read_tokens)*self.kv_bytes_per_token)
        kvwrite=tokens*(self.kv_bytes_per_token+self.index_bytes_per_token)
        indexread=0 if self.latent_dim else (context_sum+prefill_pairs)*self.index_bytes_per_token
        gemm_params=(self.mixer_parameters+self.shared_parameters+self.dense_parameters+self.latent_moe_projection_parameters+(self.layers-self.first_dense)*self.topk*self.expert_parameters)/self.tp
        gemm_flops=2*tokens*(gemm_params+self.router_parameters)+2*sampling*self.vocab*self.hidden/self.tp
        heads=math.ceil(self.value_heads/self.tp)
        # Chunkwise WY/Gram work differs from decode recurrence. Chunk64 is a
        # declared kernel blocking assumption; not taken from the gate's16 tile.
        chunk_flops=prefill_tokens*self.recurrent_layers*heads*(4*self.key_dim*self.value_dim+2*64*(self.key_dim+self.value_dim))
        decode_flops=decode_tokens*self.recurrent_layers*heads*8*self.key_dim*self.value_dim
        global_flops=4*((context_sum+prefill_pairs) if self.latent_dim else (decode_selected_sum+prefill_cache_read_tokens))*self.global_layers*math.ceil((96 if self.latent_dim else 24)/self.tp)*self.head_dim
        activation=tokens*self.hidden*2*self.layers*4/self.tp
        # GR four residual branches, or block-attention residual history traffic.
        auxiliary=activation*(4 if not self.latent_dim else 4.5)
        return {'weight_read':int(read_weights),'state_read':int(state_io),'state_write':int(state_io+prefill_requests*(self.state_bytes+self.conv_bytes)),
                'global_read':int(kvread+indexread),'global_write':int(kvwrite),
                'activation_and_residual_bytes':int(activation+auxiliary),
                'ngram_host_read':tokens*self.hidden*2 if not self.latent_dim else 0,
                'flops':gemm_flops+chunk_flops+decode_flops+global_flops,
                'routed_flops':2*tokens*(self.layers-self.first_dense)*self.topk*self.expert_parameters/self.tp,
                'chunkwise_prefill_flops':chunk_flops,'decode_recurrence_flops':decode_flops}

def load_model(directory,model_id,tp=8):
    d=Path(directory);key='kimi_k3' if model_id=='kimi_k3' else 'qwen38'
    c=json.loads((d/(key+'_config.json')).read_text())['text_config']
    rev=json.loads((d/(key+'_source.json')).read_text())['revision']
    if model_id=='kimi_k3':
        x=c['linear_attn_config'];globals_=len(x['full_attn_layers'])
        # Official NoPE code retains k_rot as a shared, UNROTATED key channel.
        return ModelGeometry(model_id,c['hidden_size'],c['num_hidden_layers'],len(x['kda_layers']),globals_,x['num_heads'],x['num_heads'],x['head_dim'],x['head_dim'],x['short_conv_kernel_size'],1,c['qk_nope_head_dim']+c['qk_rope_head_dim'],c['kv_lora_rank']+c['qk_rope_head_dim'],c['num_experts'],c['num_experts_per_token'],c['moe_intermediate_size'],c['routed_expert_hidden_size'],c['num_shared_experts'],c['vocab_size'],c['first_k_dense_replace'],c['max_position_embeddings'],.5+1/32,c['moe_intermediate_size'],rev,tp)
    if model_id!='qwen38_flash_next':raise ValueError('unknown source-locked model')
    n=c['layer_types'].count('linear_attention')
    return ModelGeometry(model_id,c['hidden_size'],c['num_hidden_layers'],n,c['num_hidden_layers']-n,c['linear_num_key_heads'],c['linear_num_value_heads'],c['linear_key_head_dim'],c['linear_value_head_dim'],c['linear_conv_kernel_dim'],c['num_key_value_heads'],c['head_dim'],0,c['num_experts'],c['num_experts_per_tok'],c['moe_intermediate_size'],c['hidden_size'],1,c['vocab_size'],0,c['max_position_embeddings'],2,c['shared_expert_intermediate_size'],rev,tp)
