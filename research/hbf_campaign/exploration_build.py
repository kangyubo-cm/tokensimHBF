"""Create a balanced, separately identified controlled-condition screen."""
import argparse,copy,hashlib,json,subprocess
from pathlib import Path
from .run_case import case_argv
from .exploration import SCHEMA,sha,validate_config

def build(root,repo,inventory_file,*,context=1024,node_requests=8,decode=128,timeout=900):
    root,repo=Path(root),Path(repo);inv=json.loads(Path(inventory_file).read_text())
    commit=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    cohort=f"b200-off-b{node_requests}-c{context}-d{decode}"
    directory=root/"exploration"/cohort;directory.mkdir(parents=True,exist_ok=True)
    plan=directory/"controlled_requests.jsonl"
    rows=[{"request_id":i,"chat_id":f"controlled-{i}","parent_chat_id":None,"session_root_id":f"controlled-{i}",
           "timestamp":0.0,"source_timestamp":0.0,"input_length":context,"output_length":decode+1,
           "hash_ids":[hashlib.sha256(f"controlled:{i}:{j}".encode()).hexdigest() for j in range((context+15)//16)]} for i in range(node_requests)]
    payload="".join(json.dumps(x)+"\n" for x in rows)
    if plan.exists():assert plan.read_text()==payload
    else:plan.write_text(payload)
    descriptors=[]
    for entry in inv["cases"]:
        if entry["phase"]!="b200_prefix_off_v1" or entry["trace"]!="traceB":continue
        source=json.loads(Path(entry["manifest_file"]).read_text());case=copy.deepcopy(next(c for c in source["cases"] if c["case_id"]==entry["case_id"]))
        assert case["configuration_sha256"]==entry["configuration_sha256"]
        mid,arch=case["model"]["id"],case["architecture"]["id"]
        cid=f"mechanism-{mid.lower()}-{arch.lower()}-{cohort}"
        assets=[]
        for part in [case["model"],case["architecture"],case["fabric"],case["runtime"],case["tensor_residency_ledger"]]:
            for f,h in [("approved_spec_file","approved_spec_sha256"),("profile_file","profile_sha256"),("model_psla_file","model_psla_sha256"),("cluster_file","cluster_sha256"),("memory_system_profile_file","memory_system_profile_sha256"),("file","sha256")]:
                if part.get(f) and part.get(h):assets.append({"file":part[f],"sha256":part[h]})
        case["trace"]["plan_file"]=str(plan);case["trace"]["request_count"]=node_requests
        args=case_argv(case,Path("RESULTS_PLACEHOLDER"));at=args.index("--results_path");del args[at:at+2]
        # A controlled burst uses balanced replicas; this is deliberately not
        # the session-affinity policy or arrival process of a production trace.
        args[args.index("--dp_affinity_policy")+1]="round_robin"
        cfg={"schema_version":SCHEMA,"experiment_scope":"controlled_conditions_only","non_scientific":False,
             "case_id":cid,"cohort":cohort,"model_id":mid,"model_name":case["model"]["name"],"architecture_id":arch,
             "platform":"B200","prefix_cache":False,"tp":case["model"]["tp"],"dp":case["model"]["dp"],
             "precision":case["model"]["precision"],"controlled_shape":{"context_tokens":context,"node_requests":node_requests,"decode_tokens":decode,"arrival_policy":"simultaneous_at_zero","dp_assignment":"round_robin"},
             "expected_requests":node_requests,"plan_file":str(plan),"plan_sha256":sha(plan),"loader_time_origin_s":0.0,
             "code_commit":commit,"bound_assets":assets,"argv":args,"timeout_s":timeout,
             "expected_runtime_flags":{"--model":case["runtime"]["model_psla_file"],"--cluster":case["runtime"]["cluster_file"],"--data_root":case["runtime"]["data_root"],"--memory_system_profile":case["runtime"]["memory_system_profile_file"],"--tensor_parallel_size":str(case["model"]["tp"]),"--data_parallel_size":str(case["model"]["dp"]),"--prefix_cache":"off","--dp_affinity_policy":"round_robin","--dataset_path":str(plan),"--request_count":str(node_requests)},
             "source_configuration_sha256":entry["configuration_sha256"],"source_manifest_file":entry["manifest_file"],"source_manifest_sha256":entry["manifest_sha256"],
             "source_asset_code_commit":entry["code_commit"],"source_fabric_sha256":case["fabric"]["profile_sha256"],
             "approval":{"status":"approved","reviewer":"manager","basis":"User delegated mechanism-first exploration; inherited reviewed model/hardware/precision/fabric, explicit synthetic controlled geometry; corrected unified runtime with focused tests."},
             "priority":0 if mid in ["M1","M2","M3","M4","M5","M6"] and arch in ["A2","A3"] else 1}
        validate_config(cfg,repo)
        file=directory/(cid+".json");blob=json.dumps(cfg,indent=2,ensure_ascii=False)+"\n"
        if file.exists():assert file.read_text()==blob
        else:file.write_text(blob)
        descriptors.append({"config":str(file),"config_sha256":sha(file),"repo":str(repo)})
    assert len(descriptors)==32
    registry={"schema_version":"hbf-exploration-registry-v1","scope":"controlled_conditions_only_not_full_trace","cohort":cohort,"cases":descriptors}
    staged=directory/"registry.json";staged.write_text(json.dumps(registry,indent=2)+"\n")
    return {"registry":str(staged),"count":32,"cohort":cohort}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--campaign-root",type=Path,required=True);p.add_argument("--repo",type=Path,required=True);p.add_argument("--inventory",type=Path,required=True);a=p.parse_args();print(json.dumps(build(a.campaign_root,a.repo,a.inventory)))
