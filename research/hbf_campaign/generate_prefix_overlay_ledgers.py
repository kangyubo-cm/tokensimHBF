"""Generate 32 prefix-on residency overlays from actual selected off ledgers.

Overlays name changed snapshot policy/cost and reference the immutable full
prefix-off ledger by SHA. Unchanged model weights/KV remain sourced there.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
sys.path.insert(0,str(REPO/"tokensim-hbf"))

from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import HbfSramMemorySystem, MemorySystemProfile
from TokenSim.hardware.hybrid_moe_memory import HybridMoeMemorySystem
from TokenSim.hardware.sparse_moe_memory import SparseMoeMemorySystem
from TokenSim.hardware.ced_engram_memory import CEDEngramMemorySystem
from TokenSim.hardware.mla_moe_memory import MLAMoeMemorySystem
from TokenSim.hardware.dense_attention_memory import DenseAttentionMemorySystem
from TokenSim.hardware.prefix_state import (requires_prefix_snapshot,
                                            snapshot_layout,snapshot_pieces)
from research.hbf_campaign.prefix_actual import load_current_approved_off_sources
from research.hbf_campaign.prefix_pair import SNAPSHOT_MINIMUM

PROFILES={
 "A0":"a0_b200_hbm_resident_prefix_on_v1.json",
 "A1":"a1_b200_hbm_cm7v_ssd_prefix_on_v1.json",
 "A2":"a2_b200_hbf_sram_prefix_on_v1.json",
 "A3":"a3_b200_h3_hbm_hbf_prefix_on_v1.json",
}
COMPARISON="whole_prefix_serving_strategy_on_vs_off_not_isolated_prefix_hit"
FINITE_CLASS={
 "M1":HybridMoeMemorySystem,"M2":HybridMoeMemorySystem,
 "M3":HybridMoeMemorySystem,"M4":HbfSramMemorySystem,
 "M5":SparseMoeMemorySystem,"M6":CEDEngramMemorySystem,
 "M7":MLAMoeMemorySystem,"M8":DenseAttentionMemorySystem,
}


def sha(path):
 return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bundle_for_group(mid,aid,selected,context):
 cases=[row["case"] for row in selected]
 off_sha={row["manifest_sha256"] for row in selected}
 off_ledger={case["tensor_residency_ledger"]["sha256"] for case in cases}
 if len(cases)!=4 or len(off_ledger)!=1:
  raise ValueError(f"{mid}:{aid} four paired off cases must share one full ledger")
 representative=cases[0]
 for case in cases[1:]:
  if (case["model"]!=representative["model"]
      or case["architecture"]!=representative["architecture"]
      or case["serving"]!=representative["serving"]
      or case["fabric"]!=representative["fabric"]):
   raise ValueError(f"{mid}:{aid} approved off structure differs across traces")
 data=REPO/"tokensim-hbf/data"
 model_file=data/"models"/Path(representative["model"]["profile_file"]).name
 device_file=data/"devices"/Path(representative["architecture"]["profile_file"]).name
 cluster_file=data/"clusters/hbf_arch_v1"/Path(representative["runtime"]["cluster_file"]).name
 profile_file=data/"memory_systems/hbf_arch_v1"/PROFILES[aid]
 if sha(model_file)!=representative["model"]["profile_sha256"]:
  raise ValueError(f"{mid}:{aid} on model precision/structure differs from off")
 if sha(device_file)!=representative["architecture"]["profile_sha256"]:
  raise ValueError(f"{mid}:{aid} on device physical profile differs from off")
 model=context.model(model_file.stem)
 device=context.device(device_file.stem)
 profile=json.loads(profile_file.read_text())
 tp,dp=representative["model"]["tp"],representative["model"]["dp"]
 quota=int(profile["prefix_snapshot_capacity_bytes_per_rank"])
 cache=CacheConfig(16,device,model,
                   parallel_config=ParallelConfig(tensor_parallel_size=tp,
                                                  data_parallel_size=dp),
                   prefix_cache_enabled=True,
                   prefix_state_snapshots_enabled=quota > 0,
                   prefix_snapshot_capacity_bytes=quota)
 needed=requires_prefix_snapshot(model,cache)
 if needed and cache.prefix_snapshot_capacity_bytes<=0:
  raise ValueError(f"{mid}:{aid} non-KV state lacks finite quota")
 page=0 if aid=="A0" else 4096
 if aid=="A0":
  internal_tile_policy="not_applicable_hbm_resident"
  internal_tile_limit=None
 else:
  finite_profile=MemorySystemProfile.from_file(profile_file)
  memory_class=FINITE_CLASS[mid]
  if memory_class is HbfSramMemorySystem:
   memory=memory_class(finite_profile,model,device,
                       tensor_parallel_size=1,pipeline_parallel_size=1)
  else:
   memory=memory_class(finite_profile,model,device,
                       tensor_parallel_size=tp,tp_rank=0)
  internal_tile_policy="capacity_bounded_dynamic"
  internal_tile_limit=memory._max_token_tile()
  if internal_tile_limit<1:
   raise ValueError(f"{mid}:{aid} finite internal tile is empty")
 samples=[]
 for previous,tokens in ((0,16),(16,32)):
  layout=snapshot_layout(model,cache,tokens,previous)
  pieces=snapshot_pieces(model,cache,tokens,previous)
  charged=(sum(math.ceil(piece.stored_bytes/page)*page for piece in pieces)
           if page else layout.stored_bytes)
  if layout.stored_bytes!=sum(piece.stored_bytes for piece in pieces):
   raise ValueError(f"{mid}:{aid} pieces do not conserve snapshot bytes")
  if needed and charged>cache.prefix_snapshot_capacity_bytes:
   raise ValueError(f"{mid}:{aid} one checkpoint exceeds declared quota")
  samples.append({
   "previous_tokens":previous,"boundary_tokens":tokens,
   "layout":asdict(layout),"checkpoint_bytes":layout.checkpoint_bytes,
   "stored_bytes":layout.stored_bytes,"piece_count":len(pieces),
   "piece_payload_bytes":sum(piece.stored_bytes for piece in pieces),
   "page_aligned_charge_bytes":charged,
   "page_padding_bytes":charged-layout.stored_bytes,
   "piece_kinds":sorted({piece.kind for piece in pieces}),
  })
 rank_rows=[{
   "rank_id":i,"tp_rank":i%tp,"dp_rank":i//tp,
   "non_kv_snapshot_required":needed,
   "effective_snapshot_quota_bytes":cache.prefix_snapshot_capacity_bytes,
   "snapshot_backing_tier":(
       "hbm" if aid=="A0" else "ssd" if aid=="A1" else "hbf"),
   "snapshot_piece_page_bytes":page,
   "internal_token_tile_policy":internal_tile_policy,
   "internal_token_tile_limit_tokens":internal_tile_limit,
 } for i in range(8)]
 return {
  "schema_version":"hbf-prefix-on-residency-overlay-v1",
  "status":"candidate_pending_manager_prefix_case_review",
  "model_id":mid,"architecture_id":aid,
  "model_revision":representative["model"]["revision"],
  "model_profile_file":str(model_file.relative_to(REPO)),
  "model_profile_sha256":sha(model_file),
  "device_profile_file":str(device_file.relative_to(REPO)),
  "device_profile_sha256":sha(device_file),
  "cluster_profile_file":str(cluster_file.relative_to(REPO)),
  "cluster_profile_sha256":sha(cluster_file),
  "prefix_memory_profile_file":str(profile_file.relative_to(REPO)),
  "prefix_memory_profile_sha256":sha(profile_file),
  "base_off_ledger_sha256":next(iter(off_ledger)),
  "base_off_manifest_file_sha256s":sorted(off_sha),
  "comparison_interpretation":COMPARISON,
  "prefix_policy_differences":[
      "full_KV_block_and_snapshot_boundary_16_with_capacity_bounded_execution_tile",
      "content_based_state_placement",
      "finite_non_KV_snapshot_quota",
      "active_ancestor_pin_retention_until_release_or_preemption",
      "snapshot_read_write_and_page_padding_charge",
  ],
  "required_state_classes_provisional":[
      "prefix_block_mapping","reuse_token_boundary",*SNAPSHOT_MINIMUM[mid]
  ],
  "profile_snapshot_quota_bytes_per_rank":quota,
  "effective_snapshot_quota_bytes_per_rank":cache.prefix_snapshot_capacity_bytes,
  "non_kv_snapshot_required":needed,
  "snapshot_piece_page_bytes":page,
  "internal_token_tile_policy":internal_tile_policy,
  "internal_token_tile_limit_tokens":internal_tile_limit,
  "snapshot_layout_samples":samples,
  "tp":tp,"dp":dp,"pp":1,"ep":1,
  "ranks":rank_rows,
  "evidence_grade":"D_analytical_state_geometry_and_quota_not_measured",
 }


def main():
 parser=argparse.ArgumentParser()
 parser.add_argument("--inventory",type=Path,required=True)
 parser.add_argument("--manifest-dir",type=Path,required=True)
 parser.add_argument("--approval-dir",type=Path,required=True)
 args=parser.parse_args()
 _,sources=load_current_approved_off_sources(
    inventory_file=args.inventory,manifest_dir=args.manifest_dir,
    approval_dir=args.approval_dir)
 groups={}
 for entry in sources.values():
  case=entry["case"]
  groups.setdefault((case["model"]["id"],case["architecture"]["id"]),[]).append(entry)
 if len(groups)!=32:raise ValueError("expected 8x4 selected off groups")
 context=HardwareContext.load(REPO/"tokensim-hbf/data")
 outdir=HERE/"profiles/prefix_on_residency"
 outdir.mkdir(parents=True,exist_ok=True)
 for mid in (f"M{i}" for i in range(1,9)):
  for aid in ("A0","A1","A2","A3"):
   overlay=bundle_for_group(mid,aid,groups[(mid,aid)],context)
   path=outdir/f"{mid.lower()}_{aid.lower()}_prefix_on_residency.json"
   path.write_text(json.dumps(overlay,indent=2,ensure_ascii=False)+"\n")
   print(mid,aid,overlay["non_kv_snapshot_required"],
         overlay["effective_snapshot_quota_bytes_per_rank"],
         overlay["snapshot_layout_samples"][0]["stored_bytes"],
         overlay["snapshot_layout_samples"][0]["page_padding_bytes"])


if __name__=="__main__":
 main()
