"""Immutable CPU execution layouts; physical placement policy is unchanged."""
from functools import lru_cache
from types import MappingProxyType

@lru_cache(maxsize=64)
def expert_layout(ordinals, experts, base_bytes, extra_bytes, stacks):
    return MappingProxyType({layer:tuple((expert%stacks,('expert_weights',layer,expert),base_bytes+int(ordinal*experts+expert<extra_bytes)) for expert in range(experts)) for layer,ordinal in ordinals})

@lru_cache(maxsize=64)
def fixed_layout(signature,stacks):
    result=[]
    for groups in signature:
        stages={}
        for stage,entries in groups:
            waves=[];total=0
            for tensor,tiles in entries:
                for offset in range(0,len(tiles),stacks):
                    wave=tiles[offset:offset+stacks];amount=sum(t[2] for t in wave);total+=amount;waves.append((tensor,wave,amount))
            stages[stage]=(total,tuple(waves))
        result.append(MappingProxyType(stages))
    return tuple(result)

@lru_cache(maxsize=16384)
def embedding_seed(kind, identity, block=0):
    import hashlib
    text = f"request:{identity}:block:{block}" if kind == "request" else f"{kind}:{identity}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
