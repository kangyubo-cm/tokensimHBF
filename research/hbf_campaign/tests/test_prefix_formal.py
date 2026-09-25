"""Prefix-on full matrix, runner and result gates without a live server."""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from research.hbf_campaign.contracts.schema import TRACE_EXPECTED, digest
from research.hbf_campaign.matrix import build_manifest
from research.hbf_campaign.prefix_formal import (
    PREFIX_ON_PHASE, PREFIX_ON_SCHEMA_VERSION,
    validate_prefix_on_case, validate_prefix_on_external_evidence,
    validate_prefix_on_manifest,
)
from research.hbf_campaign.prefix_actual import POLICY_COMPARISON_SCOPE
from research.hbf_campaign.prefix_pair import (
    OFF_REFERENCE_APPROVED, SNAPSHOT_SUPPORTED, build_pending_template,
)
from research.hbf_campaign.run_case import approval_errors, case_argv
from research.hbf_campaign.validate_result import validate_prefix_result_fields


class PrefixFormalTests(unittest.TestCase):
    def test_external_reviews_bind_exact_off_and_on_case_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/"reports").mkdir();(root/"approvals").mkdir()
            def save(path,value):
                path.write_text(json.dumps(value)+"\n")
                return hashlib.sha256(path.read_bytes()).hexdigest()
            off_id="b200-off-p1-m1-a2-tracea-q4"
            on_id=off_id.replace("-off-","-on-")
            inventory_file=root/"reports/off.json"
            inventory={
                "batch_registry_sha256":"a"*64,
                "current_cases":[{
                    "case_id":off_id,"manifest_file_sha256":"b"*64,
                    "configuration_sha256":"c"*64,
                    "code_commit":"1"*40,"run_key":"d"*64,
                    "approval_file_sha256":"e"*64,
                    "approval_id":"off-approval","task_state":"pending",
                }],
            }
            inventory_sha=save(inventory_file,inventory)
            selection_file=root/"approvals/selection.json"
            selection={
                "status":"approved","reviewer":"manager",
                "inventory_file_sha256":inventory_sha,
                "registry_sha256":"a"*64,
                "review_id":"off-selection","allowed_case_ids":[off_id],
            }
            selection_sha=save(selection_file,selection)
            difference={"runtime.memory_system_profile_sha256":{
                "off":"f"*64,"on":"0"*64}}
            profile_case={"approved_differences":difference}
            profile_file=root/"approvals/profile.json"
            profile={
                "status":"approved","reviewer":"manager","review_id":"profile-review",
                "code_commit":"2"*40,"source_off_inventory_file_sha256":inventory_sha,
                "approved_on_case_ids":[on_id],
                "case_differences":{on_id:profile_case},
            }
            profile_sha=save(profile_file,profile)
            bridge_case={"off_code_commit":"1"*40,"on_code_commit":"2"*40}
            bridge_file=root/"approvals/bridge.json"
            bridge={
                "status":"approved","reviewer":"manager","review_id":"bridge-review",
                "on_code_commit":"2"*40,
                "source_off_inventory_file_sha256":inventory_sha,
                "approved_on_case_ids":[on_id],
                "case_code_pairs":{on_id:bridge_case},
            }
            bridge_sha=save(bridge_file,bridge)
            manifest={
                "source_off_inventory_file":str(inventory_file),
                "source_off_inventory_file_sha256":inventory_sha,
                "off_selection_review_file":str(selection_file),
                "off_selection_review_file_sha256":selection_sha,
                "profile_delta_review_file":str(profile_file),
                "profile_delta_review_file_sha256":profile_sha,
                "code_bridge_review_file":str(bridge_file),
                "code_bridge_review_file_sha256":bridge_sha,
                "profile_delta_proposal":{"case_differences":{on_id:profile_case}},
                "code_bridge_proposal":{"case_code_pairs":{on_id:bridge_case}},
            }
            case={
                "case_id":on_id,"code":{"commit":"2"*40},
                "paired_off":{
                    "case_id":off_id,"manifest_file_sha256":"b"*64,
                    "configuration_sha256":"c"*64,"code_commit":"1"*40,
                    "run_key_if_formal":"d"*64,"approval_file_sha256":"e"*64,
                    "approval_id":"off-approval","selection_review_id":"off-selection",
                },
                "prefix_policy":{
                    "profile_delta_review_id":"profile-review",
                    "profile_delta_review_file_sha256":profile_sha,
                    "non_prefix_numeric_bridge_review_id":"bridge-review",
                    "non_prefix_numeric_bridge_review_file_sha256":bridge_sha,
                },
            }
            self.assertEqual(
                validate_prefix_on_external_evidence(manifest,case,root),[])
            profile["case_differences"][on_id]["approved_differences"]={}
            save(profile_file,profile)
            self.assertTrue(any("raw SHA differs" in problem for problem in
                                validate_prefix_on_external_evidence(manifest,case,root)))

    def test_full_on_matrix_and_prefix_runner_keep_off_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for tid,(n,pin,pout) in TRACE_EXPECTED.items():
                meta={
                    "trace_id":tid,"request_count":n,"input_tokens":pin,
                    "output_tokens":pout,"max_total_tokens":100000,
                    "source_path":str(root/f"{tid}.source.jsonl"),
                    "source_sha256":"a"*64,"plan_path":str(root/f"{tid}.jsonl"),
                    "plan_sha256":"b"*64,"source_t0_s":0.0,
                    "source_t_last_s":7199.0,"source_window_s":7200,
                    "source_active_span_s":7199.0,"scale":n/(7200*4),
                    "arrival_window_s":n/4,
                    "arrival_last_s":7199*n/(7200*4),
                    "session_count":n,"open_loop":True,"no_second_scaling":True,
                }
                (root/f"{tid}_q4_root_v1.jsonl.meta.json").write_text(json.dumps(meta))
                (root/f"{tid}_q4_root_v1.jsonl").write_text("")
            off=build_manifest(plans_dir=root,code_root=Path.cwd(),code_commit="1"*40)
            off_file=root/"off.json"
            off_file.write_text(json.dumps(off)+"\n")
            pending=build_pending_template(off_file)
            h100_off=copy.deepcopy(off)
            h100_off["phase"]="h100_prefix_off_v1"
            for item in h100_off["cases"]:
                item["case_id"]=item["case_id"].replace("b200-off-","h100-off-",1)
                item["architecture"]["platform"]="H100"
                item["configuration_sha256"]=digest({
                    k:v for k,v in item.items() if k!="configuration_sha256"})
            h100_off_file=root/"h100_off.json"
            h100_off_file.write_text(json.dumps(h100_off)+"\n")
            self.assertEqual(build_pending_template(h100_off_file)["phase"],
                             "h100_prefix_on_pending_v1")
            cases=[]
            for case in pending["cases"]:
                aid=case["architecture"]["id"]
                case["code"]={"commit":"2"*40,"dirty":False,"root":"/on"}
                case["capability"]={"state":"supported"}
                case["required_observability"]["status"]="frozen"
                case["required_observability"]["counter_names"]=["prefix_snapshot_write_bytes"]
                case["required_observability"]["resource_kinds"]=["hbm_array"]
                case["required_observability"]["tensor_classes"]=["weights"]
                case["required_observability"]["required_capabilities"]=["prefix_state_snapshot"]
                case["paired_off"].update({
                    "reference_state":OFF_REFERENCE_APPROVED,
                    "approval_file_sha256":"c"*64,"approval_id":"fixture-off",
                    "selection_review_file_sha256":"d"*64,
                    "selection_review_id":"fixture-selection",
                })
                case["prefix_policy"]={
                    "comparison_interpretation":POLICY_COMPARISON_SCOPE,
                    "prefix_kv_block_tokens":16,"snapshot_boundary_tokens":16,
                    "internal_token_tile_policy":(
                        "not_applicable_hbm_resident" if aid=="A0" else "capacity_bounded_dynamic"),
                    "internal_token_tile_limit_tokens":None if aid=="A0" else 1024,
                    "content_based_state_placement":True,
                    "snapshot_write_read_cost_status":"analytical_modeled",
                    "snapshot_quota_bytes_per_rank":1024,
                    "snapshot_piece_page_alignment_bytes":0 if aid=="A0" else 4096,
                    "retention_policy":"active_ancestor_pinned_until_release_or_preemption",
                    "eviction_policy":"finite_quota_lru_with_pinned_references",
                    "profile_delta_review_state":"manager_approved",
                    "profile_delta_review_id":"fixture-profile-review",
                    "profile_delta_review_file_sha256":"3"*64,
                    "non_prefix_numeric_bridge_review_state":"manager_approved",
                    "non_prefix_numeric_bridge_review_id":"fixture-code-bridge",
                    "non_prefix_numeric_bridge_review_file_sha256":"4"*64,
                }
                case["prefix_restore"].update({
                    "state":SNAPSHOT_SUPPORTED,
                    "model_contract_status":"manager_approved",
                    "manager_review_id":"fixture-runtime-review",
                    "restore_boundary_evidence_sha256":"e"*64,
                    "snapshot_cost_evidence_sha256":"f"*64,
                })
                case["configuration_sha256"]=digest({
                    k:v for k,v in case.items() if k!="configuration_sha256"})
                cases.append(case)
            on={
                "schema_version":PREFIX_ON_SCHEMA_VERSION,
                "campaign_id":"hbf_arch_v1","phase":PREFIX_ON_PHASE,
                "comparison_interpretation":POLICY_COMPARISON_SCOPE,
                "source_off_inventory_file_sha256":"a"*64,
                "off_selection_review_file_sha256":"b"*64,
                "prefix_followup":{"state":"current_on_phase","paired_case_count":128},
                "formal_ready_case_ids":[],
                "cases":cases,
            }
            self.assertEqual(validate_prefix_on_manifest(on),[])
            h100_on=copy.deepcopy(on)
            h100_on["phase"]="h100_prefix_on_v1"
            for item in h100_on["cases"]:
                item["case_id"]=item["case_id"].replace("b200-on-","h100-on-",1)
                item["paired_off"]["case_id"]=item["paired_off"]["case_id"].replace(
                    "b200-off-","h100-off-",1)
                item["architecture"]["platform"]="H100"
                item["configuration_sha256"]=digest({
                    k:v for k,v in item.items() if k!="configuration_sha256"})
            self.assertEqual(validate_prefix_on_manifest(h100_on),[])
            mixed=copy.deepcopy(on)
            catalog_case=next(c for c in mixed["cases"]
                              if c["model"]["id"]=="M7"
                              and c["architecture"]["id"]=="A2")
            catalog_case["architecture"]["approved_spec_sha256"]="7"*64
            catalog_case["architecture"]["approved_spec_file"]="/other-approved-catalog.json"
            catalog_case["configuration_sha256"]=digest({
                k:v for k,v in catalog_case.items() if k!="configuration_sha256"})
            self.assertEqual(validate_prefix_on_manifest(mixed),[])
            catalog_case["architecture"]["spec"]["hbf_capacity_bytes_per_gpu"]+=1
            catalog_case["configuration_sha256"]=digest({
                k:v for k,v in catalog_case.items() if k!="configuration_sha256"})
            self.assertTrue(validate_prefix_on_manifest(mixed))
            first=cases[0]
            argv=case_argv(first,root/"result")
            self.assertEqual(argv[argv.index("--prefix_cache")+1],"on")
            self.assertEqual(first["serving"]["target_qps_node"],4)
            wrong=json.loads(json.dumps(on))
            wrong["cases"][0]["serving"]["target_qps_node"]=5
            wrong["cases"][0]["configuration_sha256"]=digest({
                k:v for k,v in wrong["cases"][0].items() if k!="configuration_sha256"})
            self.assertTrue(validate_prefix_on_manifest(wrong))
            approval={
                "schema_version":"hbf-approval-v1","status":"approved",
                "campaign_id":"hbf_arch_v1","phase":PREFIX_ON_PHASE,
                "configuration_schema_version":PREFIX_ON_SCHEMA_VERSION,
                "manifest_file_sha256":"a"*64,"code_commit":"2"*40,
                "reviewer":"manager","allowed_case_ids":[first["case_id"]],
            }
            self.assertEqual(approval_errors(on,first,approval,"a"*64),[])
            formal=copy.deepcopy(first)
            formal["model"]["profile_sha256"]="a"*64
            formal["model"]["revision"]="fixture-revision"
            formal["architecture"]["profile_sha256"]="b"*64
            formal["fabric"]["profile_sha256"]="c"*64
            formal["runtime"]["model_psla_sha256"]="d"*64
            formal["runtime"]["cluster_sha256"]="e"*64
            formal["runtime"]["memory_system_profile_sha256"]="f"*64
            formal["tensor_residency_ledger"]["sha256"]="1"*64
            formal["configuration_sha256"]=digest({
                k:v for k,v in formal.items() if k!="configuration_sha256"})
            self.assertEqual(validate_prefix_on_case(formal,formal=True),[])
            formal["prefix_restore"]["snapshot_cost_evidence_sha256"]=None
            formal["configuration_sha256"]=digest({
                k:v for k,v in formal.items() if k!="configuration_sha256"})
            self.assertTrue(any("state/cost evidence" in issue
                                for issue in validate_prefix_on_case(formal,formal=True)))
            missing={"reuse_hit_blocks":1,"reuse_hit_tokens":16,
                     "prefix_cache_hit_rate":0.5,
                     "campaign_memory_per_rank":[{
                         "rank":i,"prefix_snapshot_write_bytes":0,
                         "prefix_snapshot_padding_write_bytes":0,
                         "prefix_snapshot_read_bytes":0,
                         "prefix_snapshot_restores":0,
                         "prefix_snapshot_used_bytes":0,
                         "prefix_snapshot_capacity_bytes":1024,
                         "prefix_snapshot_evictions":0,
                         "prefix_snapshot_publish_rejected":0,
                     } for i in range(8)]}
            self.assertTrue(any("lacks any state restore" in issue
                                for issue in validate_prefix_result_fields(first,missing)))
            missing["campaign_memory_per_rank"][0]["prefix_snapshot_restores"]=1
            self.assertEqual(validate_prefix_result_fields(first,missing),[])
            a0_case=next(c for c in cases if c["architecture"]["id"]=="A0"
                         and c["model"]["id"]=="M1")
            a0_result=copy.deepcopy(missing)
            a0_result["reuse_hit_blocks"]=0
            a0_result["reuse_hit_tokens"]=0
            a0_result["prefix_cache_hit_rate"]=0.0
            for rank in a0_result["campaign_memory_per_rank"]:
                rank["prefix_snapshot_read_bytes"]=None
                rank["prefix_snapshot_read_status"]="not_modeled_included_in_analytical_state_work"
            self.assertEqual(validate_prefix_result_fields(a0_case,a0_result),[])
            a0_result["campaign_memory_per_rank"][0]["prefix_snapshot_read_bytes"]=0
            self.assertTrue(any("must be null/included" in issue
                                for issue in validate_prefix_result_fields(a0_case,a0_result)))


if __name__=="__main__":
    unittest.main()
