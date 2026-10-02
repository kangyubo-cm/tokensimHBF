"""Static HBM-first deployment; overflow alone uses the backing/cache path.

This is initialization-time tensor residency, not a runtime balancing mechanism.
Reserve the configured maximum step workspace and one dynamic tile per stack.
"""
import math

def initialize_hbm_first(memory, workspace_tokens=8192):
    m=memory;profile=m.profile
    if profile.mode not in {"hbm_ssd","h3_hbm_hbf"}:return
    # Undo the older whole-model/embedding reservation before making one plan.
    for i,c in enumerate(m.caches):c.capacity_bytes += m.pinned_model_bytes_per_stack[i]
    m.pinned_model_bytes_per_stack=[0]*profile.stacks
    m.pin_model_weights_in_hbm=False;m.pin_embedding_in_hbm=False
    m._hbm_weight_keys=set();m._static_weight_prefixes={c.name for c in m.model.weight_components}|{"expert_weights","output","hash_table","weight"}
    stage=profile.staging_reserved_bytes_per_stack if profile.mode=="hbm_ssd" else 0
    workspace=stage+math.ceil(workspace_tokens*m.activation_workspace_bytes_per_token/profile.stacks)+m.dequant_workspace_bytes_per_stack+m._extra_workspace_bytes_per_stack
    budget=[max(0,m.near_bytes_per_stack-workspace-profile.weight_tile_bytes)]*profile.stacks
    active=[c for c in m.model.weight_components if c.access_pattern!='inactive_checkpoint']
    active_bytes=sum(int(round(c.rank_stored_bytes(m.tp,1))) for c in active)
    base,extra=divmod(active_bytes,profile.stacks);full=[base+int(i<extra) for i in range(profile.stacks)]
    if all(full[i]<=budget[i] for i in range(profile.stacks)):
        m.pinned_model_bytes_per_stack=full;m.pin_model_weights_in_hbm=True;m.pin_embedding_in_hbm=True
    else:
        # Small repeatedly used tensors first; deterministic existing physical
        # tile order then experts. No popularity prediction or rebalance.
        embedding=sum(int(round(c.rank_stored_bytes(m.tp,1))) for c in active if c.access_pattern=='token_embedding')
        base,extra=divmod(embedding,profile.stacks);emb=[base+int(i<extra) for i in range(profile.stacks)]
        if all(emb[i]<=budget[i] for i in range(profile.stacks)):
            m.pin_embedding_in_hbm=True
            for i,n in enumerate(emb):m.pinned_model_bytes_per_stack[i]+=n;budget[i]-=n
        def add(tile):
            stack,key,amount=tile
            if amount<=budget[stack]:
                budget[stack]-=amount;m.pinned_model_bytes_per_stack[stack]+=amount;m._hbm_weight_keys.add((stack,key))
        for tile in m.output_tiles:add(tile)
        for groups in m.fixed_weight_groups:
            for entries in groups.values():
                for kind,tiles in entries:
                    for tile in tiles:add(tile)
        # Current partial case is K3, whose expert fits one existing cache tile.
        for layer,ordinal in m.expert_layer_ordinals.items():
            for expert in range(m.model.moe.num_experts):
                amount=m.expert_base_bytes+int(ordinal*m.model.moe.num_experts+expert<m.expert_extra_bytes)
                add((expert%profile.stacks,('expert_weights',layer,expert),amount))
    for i,c in enumerate(m.caches):c.capacity_bytes-=m.pinned_model_bytes_per_stack[i]
    m.hbm_component_pinned_bytes={}
    if m.pin_model_weights_in_hbm:
        m.hbm_component_pinned_bytes={c.name:int(round(c.rank_stored_bytes(m.tp,1))) for c in active}
    else:
        output_offset=0;routed=[c for c in active if c.access_pattern=='routed_expert']
        expert_pinned=sum(m.expert_base_bytes+int(ordinal*m.model.moe.num_experts+expert<m.expert_extra_bytes)
                          for layer,ordinal in m.expert_layer_ordinals.items() for expert in range(m.model.moe.num_experts)
                          if (expert%profile.stacks,('expert_weights',layer,expert)) in m._hbm_weight_keys)
        for c in active:
            amount=int(round(c.rank_stored_bytes(m.tp,1)))
            if c.access_pattern=='token_embedding':value=amount if m.pin_embedding_in_hbm else 0
            elif c.access_pattern=='routed_expert':value=expert_pinned if len(routed)==1 else None
            elif c.access_pattern=='output':
                end=output_offset+amount;value=0
                for stack,key,n in m.output_tiles:
                    if (stack,key) in m._hbm_weight_keys:
                        start=key[-1]*profile.weight_tile_bytes
                        value+=max(0,min(start+n,end)-max(start,output_offset))
                output_offset=end
            else:
                value=sum(n for groups in m.fixed_weight_groups for entries in groups.values() for _,tiles in entries
                          for stack,key,n in tiles if key[0]==c.name and (stack,key) in m._hbm_weight_keys)
            m.hbm_component_pinned_bytes[c.name]=value
    pinned=sum(m.pinned_model_bytes_per_stack);m.stats['model_pinned_bytes']=pinned
    m.hbm_weight_deployment={'policy':'hbm_first_static_capacity_v1','active_rank_weight_bytes':active_bytes,'pinned_rank_weight_bytes':pinned,'spilled_rank_weight_bytes':active_bytes-pinned,'workspace_tokens':workspace_tokens,'reserved_peak_workspace_bytes_per_stack':workspace,'dynamic_tile_slack_bytes_per_stack':profile.weight_tile_bytes,'physical_mapping':'existing_static_tile_and_expert_order','runtime_rebalance':False}

def is_pinned(memory,stack,key):
    if key[0] not in getattr(memory,'_static_weight_prefixes',()):return False
    return memory.pin_model_weights_in_hbm or (stack,key) in memory._hbm_weight_keys
