"""Generate eight A1 rank ledgers and seven model-specific TP/DP clusters."""
from __future__ import annotations
import hashlib,json,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
DATA=REPO/"tokensim-hbf/data"
sys.path.insert(0,str(REPO/"tokensim-hbf"))

from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import HbfSramMemorySystem,MemorySystemProfile
from TokenSim.hardware.hybrid_moe_memory import HybridMoeMemorySystem
from TokenSim.hardware.sparse_moe_memory import SparseMoeMemorySystem
from TokenSim.hardware.ced_engram_memory import CEDEngramMemorySystem
from TokenSim.hardware.mla_moe_memory import MLAMoeMemorySystem
from TokenSim.hardware.dense_attention_memory import DenseAttentionMemorySystem

CORE_COMMIT="96f437e2a51e6a0176166a711c4a1c69441d5009"
SELECTED=(
 ("M1","qwen3.5-35b-a3b-fp8",2,HybridMoeMemorySystem),
 ("M2","qwen3.5-397b-a17b-fp8",8,HybridMoeMemorySystem),
 ("M3","kimi-linear-48b-a3b-bf16",2,HybridMoeMemorySystem),
 ("M4","gdn2-1.3b-pure",1,HbfSramMemorySystem),
 ("M5","deepseek-v4-flash-fp4",4,SparseMoeMemorySystem),
 ("M6","deepseek-v4.1-flash-fp4",8,CEDEngramMemorySystem),
 ("M7","kimi-k2.7-code-int4",8,MLAMoeMemorySystem),
 ("M8","llama-3.1-405b-fp8",8,DenseAttentionMemorySystem),
)


def sha(path:Path)->str:
 return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path:Path)->str:
 return str(path.relative_to(REPO))


def write(path:Path,value)->None:
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n")


def main():
 ctx=HardwareContext.load(DATA)
 profile_file=DATA/"memory_systems/hbf_arch_v1/a1_b200_hbm_cm7v_ssd_v1.json"
 device_file=DATA/"devices/b200_hbm_ssd_control_v1.yaml"
 template_file=DATA/"clusters/hbf_arch_v1/m8_a1_b200_tp8.json"
 profile=MemorySystemProfile.from_file(profile_file)
 device=ctx.device(profile.device_id)
 template=json.loads(template_file.read_text())
 assert profile.mode=="hbm_ssd" and profile.stacks==4
 assert profile.hbm_cache_bytes_per_stack*profile.stacks==193273528320
 assert profile.media_capacity_bytes_per_stack==3200000000000
 assert profile.controller_sram_bytes_per_stack==0
 for mid,model_id,tp,klass in SELECTED:
  dp=8//tp
  cluster_name=(f"{mid.lower()}_a1_b200_tp{tp}_dp{dp}.json"
                if dp>1 else f"{mid.lower()}_a1_b200_tp{tp}.json")
  cluster_file=DATA/"clusters/hbf_arch_v1"/cluster_name
  cluster=json.loads(json.dumps(template))
  cluster["parallel_config"]["tensor_parallel_size"]=tp
  cluster["parallel_config"]["data_parallel_size"]=dp
  if mid=="M8":
   assert cluster==template
  else:
   write(cluster_file,cluster)
  model=ctx.model(model_id)
  a0_file=HERE/"profiles/a0_residency"/f"{mid.lower()}_a0_tensor_residency.json"
  a0=json.loads(a0_file.read_text())
  assert a0["source_revision"] and a0["source_model"]==f"tokensim-hbf/data/models/{model_id}.yaml"
  source_model=REPO/a0["source_model"]
  source_psla=REPO/a0["source_psla"]
  a2_file=DATA/"memory_systems/hbf_arch_v1"/f"{mid.lower()}_a2_tensor_residency.json"
  ranks=[]
  for i in range(8):
   tp_rank=i%tp
   if klass is HbfSramMemorySystem:
    system=klass(profile,model,device,tensor_parallel_size=1,pipeline_parallel_size=1)
   else:
    system=klass(profile,model,device,tensor_parallel_size=tp,tp_rank=tp_rank)
   rank=system.residency_ledger(i)
   rank["tp_rank"]=tp_rank
   rank["dp_rank"]=i//tp
   assert rank["near_cache_tier"]=="hbm"
   assert rank["near_cache_capacity_bytes_per_stack"]==profile.hbm_cache_bytes_per_stack
   reserved=rank.get("staging_reserved_bytes_per_stack",
                     rank.get("hbf_staging_reserved_bytes_per_stack"))
   assert reserved==profile.staging_reserved_bytes_per_stack
   maximum=rank.get("maximum_internal_token_tile",rank.get("maximum_token_tile"))
   assert maximum>=1
   assert all(row["backing_tier"]=="ssd" for row in rank["rows"]
              if row.get("backing_tier") is not None)
   ranks.append(rank)
  ledger={
   "schema_version":"hbf-a1-residency-bundle-v1",
   "status":"config_candidate_pending_manager_review",
   "architecture_id":"A1",
   "model_id":mid,
   "model_name":model_id,
   "source_revision":a0["source_revision"],
   "source_model":rel(source_model),"source_model_sha256":sha(source_model),
   "source_psla":rel(source_psla),"source_psla_sha256":sha(source_psla),
   "source_a0_ledger":rel(a0_file),"source_a0_ledger_sha256":sha(a0_file),
   "source_a2_ledger":rel(a2_file),"source_a2_ledger_sha256":sha(a2_file),
   "source_device":rel(device_file),"source_device_sha256":sha(device_file),
   "source_memory_profile":rel(profile_file),"source_memory_profile_sha256":sha(profile_file),
   "source_cluster":rel(cluster_file),"source_cluster_sha256":sha(cluster_file),
   "derivation_core_commit":CORE_COMMIT,
   "derivation":"actual A1 MemorySystemProfile plus model-specific finite-memory residency_ledger per TP rank; DP replica copies",
   "research_assumptions":{
      "HBM_capacity_bytes_per_gpu":profile.hbm_cache_bytes_per_stack*profile.stacks,
      "SSD_drive_count_per_gpu":profile.stacks,
      "SSD_capacity_bytes_each":profile.media_capacity_bytes_per_stack,
      "host_dram_cache":False,
      "SSD_intrinsic_QD1_read_s":profile.read_page_latency_s,
      "SSD_intrinsic_QD1_write_s":profile.write_page_latency_s,
      "SSD_read_IOPS_each":profile.ssd_read_iops_per_stack,
      "SSD_write_IOPS_each":profile.ssd_write_iops_per_stack,
      "SSD_mixed_IOPS_each":profile.ssd_mixed_iops_per_stack,
      "evidence_grade":"D",
      "measurement_status":"analytical_hypothesis_not_measured_B200_CM7V_pair",
   },
   "tp":tp,"dp":dp,"pp":1,"ep":1,"ranks":ranks,
  }
  target=HERE/"profiles/a1_residency"/f"{mid.lower()}_a1_tensor_residency.json"
  write(target,ledger)
  print(mid,cluster_name,len(ranks),sum(len(x["rows"]) for x in ranks),
        ranks[0].get("maximum_internal_token_tile",ranks[0].get("maximum_token_tile")))


if __name__=="__main__":
 main()
