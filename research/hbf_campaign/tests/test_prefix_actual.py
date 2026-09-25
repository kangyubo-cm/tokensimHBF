"""Exact per-cell approved off version selection stays pending for on execution."""
from __future__ import annotations
import copy,hashlib,json,tempfile,unittest
from pathlib import Path

from research.hbf_campaign.contracts.schema import TRACE_EXPECTED,task_run_key,validate_manifest
from research.hbf_campaign.matrix import build_manifest
from research.hbf_campaign.prefix_actual import (
    ACTUAL_TEMPLATE_VERSION,POLICY_COMPARISON_SCOPE,
    build_actual_pending_template,compare_actual_paired_results,
    load_current_approved_off_sources,
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PrefixActualTests(unittest.TestCase):
    def test_two_real_approved_versions_select_each_off_case_exactly_once(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            plans=root/"plans";plans.mkdir()
            manifests=root/"manifests";manifests.mkdir()
            approvals=root/"approvals";approvals.mkdir()
            for tid,(n,pin,pout) in TRACE_EXPECTED.items():
                meta={
                    "trace_id":tid,"request_count":n,"input_tokens":pin,
                    "output_tokens":pout,"max_total_tokens":100000,
                    "source_path":str(root/f"{tid}.source.jsonl"),
                    "source_sha256":"a"*64,"plan_path":str(plans/f"{tid}.jsonl"),
                    "plan_sha256":"b"*64,"source_t0_s":0.0,
                    "source_t_last_s":7199.0,"source_window_s":7200,
                    "source_active_span_s":7199.0,"scale":n/(7200*4),
                    "arrival_window_s":n/4,"arrival_last_s":7199*n/(7200*4),
                    "session_count":n,"open_loop":True,"no_second_scaling":True,
                }
                (plans/f"{tid}_q4_root_v1.jsonl.meta.json").write_text(json.dumps(meta))
                (plans/f"{tid}_q4_root_v1.jsonl").write_text("")
            inventory_rows=[]
            for index,commit in enumerate(("1"*40,"2"*40)):
                manifest=build_manifest(plans_dir=plans,code_root=Path.cwd(),
                                        code_commit=commit)
                manifest_file=manifests/f"batch{index}.json"
                manifest_file.write_text(json.dumps(manifest)+"\n")
                manifest_sha=sha(manifest_file)
                cases=manifest["cases"][index*64:(index+1)*64]
                approval={
                    "schema_version":"hbf-approval-v1","status":"approved",
                    "campaign_id":manifest["campaign_id"],"phase":manifest["phase"],
                    "configuration_schema_version":manifest["schema_version"],
                    "manifest_file_sha256":manifest_sha,
                    "code_commit":commit,"reviewer":"manager",
                    "approval_id":f"fixture-batch{index}",
                    "allowed_case_ids":[c["case_id"] for c in cases],
                }
                approval_file=approvals/f"batch{index}.json"
                approval_file.write_text(json.dumps(approval)+"\n")
                approval_sha=sha(approval_file)
                for case in cases:
                    cid=case["case_id"]
                    inventory_rows.append({
                        "case_id":cid,"model":case["model"]["id"],
                        "architecture":case["architecture"]["id"],
                        "trace":case["trace"]["id"],"priority":case["priority"],
                        "batch_index":index,
                        "manifest_file":str(manifest_file),
                        "manifest_file_sha256":manifest_sha,
                        "approval_file":str(approval_file),
                        "approval_file_sha256":approval_sha,
                        "approval_id":approval["approval_id"],
                        "code_commit":commit,
                        "configuration_sha256":case["configuration_sha256"],
                        "run_key":task_run_key("formal",cid,manifest_sha,
                                              case["configuration_sha256"],commit),
                        "task_state":"pending","attempt":0,
                        "plan_sha256":case["trace"]["plan_sha256"],
                        "source_sha256":case["trace"]["source_sha256"],
                    })
            inventory={
                "schema_version":"hbf-current-approved-off-inventory-v1",
                "status":"identity_inventory_pending_manager_prefix_selection_review",
                "errors":[],"current_logical_case_count":128,
                "batch_registry_sha256":"c"*64,
                "current_cases":inventory_rows,
            }
            inventory_file=root/"off_inventory.json"
            inventory_file.write_text(json.dumps(inventory)+"\n")
            review={
                "status":"approved","reviewer":"manager",
                "review_id":"fixture-selection",
                "inventory_file_sha256":sha(inventory_file),
                "registry_sha256":"c"*64,"selected_case_count":128,
                "allowed_case_ids":[row["case_id"] for row in inventory_rows],
            }
            review_file=root/"selection_review.json"
            review_file.write_text(json.dumps(review)+"\n")
            template=build_actual_pending_template(
                inventory_file=inventory_file,manifest_dir=manifests,
                approval_dir=approvals,selection_review_file=review_file)
            self.assertEqual(template["schema_version"],ACTUAL_TEMPLATE_VERSION)
            self.assertEqual(template["comparison_interpretation"],POLICY_COMPARISON_SCOPE)
            self.assertEqual(template["generation"]["selected_off_manifest_count"],2)
            self.assertEqual(template["formal_ready_case_ids"],[])
            self.assertEqual(len(template["cases"]),128)
            self.assertTrue(validate_manifest(template),"formal queue must reject on template schema")
            self.assertEqual({case["paired_off"]["code_commit"] for case in template["cases"]},
                             {"1"*40,"2"*40})
            self.assertTrue(all(case["paired_off"]["reference_state"]=="manager_selected_approved_off"
                                and case["capability"]["state"]=="pending_full_state_snapshot"
                                and case["code"]["commit"] is None for case in template["cases"]))
            on_file=root/"pending_on.json"
            on_file.write_text(json.dumps(template)+"\n")
            compared=compare_actual_paired_results(
                off_inventory_file=inventory_file,on_manifest_file=on_file,
                manifest_dir=manifests,approval_dir=approvals,
                selection_review_file=review_file)
            self.assertEqual(compared["case_count"],128)
            self.assertEqual(compared["comparison_interpretation"],
                             POLICY_COMPARISON_SCOPE)
            self.assertTrue(all(row["state"]=="pending_full_state_snapshot"
                                and all(v["state"]=="not_modeled"
                                        for v in row["metrics"].values())
                                for row in compared["comparisons"]))
            bad=copy.deepcopy(inventory)
            bad["current_cases"][0]["run_key"]="0"*64
            bad_file=root/"bad_inventory.json"
            bad_file.write_text(json.dumps(bad)+"\n")
            with self.assertRaisesRegex(ValueError,"run identity differs"):
                load_current_approved_off_sources(
                    inventory_file=bad_file,manifest_dir=manifests,
                    approval_dir=approvals)
            wrong=copy.deepcopy(review)
            wrong["allowed_case_ids"]=wrong["allowed_case_ids"][:-1]
            wrong_file=root/"wrong_review.json"
            wrong_file.write_text(json.dumps(wrong)+"\n")
            with self.assertRaisesRegex(ValueError,"manager off selection review"):
                build_actual_pending_template(
                    inventory_file=inventory_file,manifest_dir=manifests,
                    approval_dir=approvals,selection_review_file=wrong_file)


if __name__=="__main__":
    unittest.main()
