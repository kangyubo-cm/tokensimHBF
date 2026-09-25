"""One-time, deterministic finish of approved CPU-only prefix bindings and autonomous deployment."""
from pathlib import Path
import argparse,copy,hashlib,json,sqlite3,sys
ROOT=Path("/home/kyb/HBFidea/campaigns/hbf_arch_v1")
RUNTIME="0ebbcf9e19aa65c74d226a042dac05c818f4c8ae"
sys.path.insert(0,str(ROOT/"releases"/RUNTIME))
from research.hbf_campaign.contracts.schema import digest,task_run_key
from research.hbf_campaign.prefix_actual import build_actual_pending_template
from research.hbf_campaign.prefix_formal import validate_prefix_on_manifest,validate_prefix_on_external_evidence
from research.hbf_campaign.run_case import approval_errors
from research.hbf_campaign.pending_migration import Migration

OP="autonomous-on256-final-v1"
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    b=(json.dumps(v,indent=2,ensure_ascii=False)+"\n").encode()
    if p.exists():
        if p.read_bytes()!=b:raise RuntimeError("immutable output already differs: "+str(p))
    else:p.write_bytes(b)
    return p
def rebind(v,old,new):
    if isinstance(v,str):
        if v==old:return new
        a=str(ROOT/"releases"/old);b=str(ROOT/"releases"/new)
        if v==a or v.startswith(a+"/"):return b+v[len(a):]
        return v
    if isinstance(v,list):return [rebind(x,old,new) for x in v]
    if isinstance(v,dict):return {k:rebind(x,old,new) for k,x in v.items()}
    return v
OMIT={"configuration_sha256","paired_off","profile_delta_review_id","profile_delta_review_file_sha256",
      "non_prefix_numeric_bridge_review_id","non_prefix_numeric_bridge_review_file_sha256"}
def science(v):
    if isinstance(v,dict):return {k:science(x) for k,x in v.items() if k not in OMIT}
    if isinstance(v,list):return [science(x) for x in v]
    return v

def prepare():
    pause=read(ROOT/"queue/admission_control.json")
    assert pause["allow_new_starts"] is False
    db=sqlite3.connect(ROOT/"queue/tasks.sqlite3");db.row_factory=sqlite3.Row
    batches=[];old_pending=[];report=[]
    for platform,oldcommit,newcommit,oldfile in [
        ("B200","979784ec1c3be4ea573c020aba77d35c03713ff4","733fd5a58a72ce00918d41bc4af348fb5fc3ecb0","b200_prefix_on_128_979784e.json"),
        ("H100","5708ce080d2b319aa7a23573e2dee62574d4e151","ce25cacba97eb51ee5f9595835aa438f82d49f43","h100_prefix_on_128_5708ce0.json")]:
        stem=platform.lower()+"_autonomous_cpu_on_v1"
        ip=ROOT/"reports"/("migration_cpu-backport-off-204-paused-1bd-20260925-01_"+platform.lower()+"_off_inventory.json")
        inventory=read(ip)
        assert len(inventory["current_cases"])==128 and not inventory["errors"]
        selection=write(ROOT/"approvals"/(stem+"_off_selection.json"),{
            "status":"approved","reviewer":"manager","review_id":stem+"-off-selection",
            "inventory_file_sha256":sha(ip),"registry_sha256":inventory["batch_registry_sha256"],
            "selected_case_count":128,"allowed_case_ids":[x["case_id"] for x in inventory["current_cases"]],
            "review_basis":"Actual guarded off migration inventory; previously reviewed source-specific CPU-only transformations."})
        template=build_actual_pending_template(inventory_file=ip,manifest_dir=ROOT/"queue/manifests",
            approval_dir=ROOT/"approvals",selection_review_file=selection,platform=platform)
        pairs={c["case_id"]:c["paired_off"] for c in template["cases"]}
        source=ROOT/"queue/manifests"/oldfile;old=read(source);m=rebind(copy.deepcopy(old),oldcommit,newcommit)
        assert len(m["cases"])==128
        byid={c["case_id"]:c for c in old["cases"]}
        for case in m["cases"]:case["paired_off"]=pairs[case["case_id"]]
        for label,bodykey,idkey in [
            ("profile_delta","case_differences","code_commit"),
            ("code_bridge","case_code_pairs","on_code_commit")]:
            body=m[label+"_proposal"]
            body[idkey]=newcommit
            body["source_off_inventory_file_sha256"]=sha(ip)
            for cid,item in body[bodykey].items():
                pair=pairs[cid]
                item.update(off_manifest_file_sha256=pair["manifest_file_sha256"],
                    off_configuration_sha256=pair["configuration_sha256"],off_code_commit=pair["code_commit"],
                    off_run_key=pair["run_key_if_formal"],on_code_commit=newcommit)
            proof={**body,"status":"approved","reviewer":"manager","review_id":stem+"-"+label,
                "approved_on_case_ids":list(pairs),
                "review_basis":"Old approved prefix policy and numeric bridge reused; only the accepted CPU-only commits and exact current off identities change. Physical model, traces, precision and prefix policy are asserted equal below."}
            rp=write(ROOT/"approvals"/(stem+"_"+label+".json"),proof)
            m[label+"_review_file"]=str(rp);m[label+"_review_file_sha256"]=sha(rp)
            for case in m["cases"]:
                policy=case["prefix_policy"]
                prefix="profile_delta" if label=="profile_delta" else "non_prefix_numeric_bridge"
                policy[prefix+"_review_id"]=proof["review_id"]
                policy[prefix+"_review_file_sha256"]=sha(rp)
                policy[prefix+"_review_state"]="manager_approved"
        m.update(source_off_inventory_file=str(ip),source_off_inventory_file_sha256=sha(ip),
            off_selection_review_file=str(selection),off_selection_review_file_sha256=sha(selection),
            off_selection_review_id=read(selection)["review_id"])
        m["generation"].update(selected_off_manifest_count=template["generation"]["selected_off_manifest_count"],
            profile_delta_proposal_digest=digest(m["profile_delta_proposal"]["case_differences"]),
            code_bridge_proposal_digest=digest(m["code_bridge_proposal"]["case_code_pairs"]))
        for case in m["cases"]:
            cid=case["case_id"]
            assert science(rebind(case,newcommit,oldcommit))==science(byid[cid]),cid+": science changed"
            case["configuration_sha256"]=digest({k:v for k,v in case.items() if k!="configuration_sha256"})
            for part in [case["model"],case["architecture"],case["fabric"],case["runtime"],case["tensor_residency_ledger"]]:
                for field,hashfield in [("approved_spec_file","approved_spec_sha256"),("profile_file","profile_sha256"),
                        ("model_psla_file","model_psla_sha256"),("cluster_file","cluster_sha256"),
                        ("memory_system_profile_file","memory_system_profile_sha256"),("file","sha256")]:
                    if part.get(field) and part.get(hashfield):assert sha(part[field])==part[hashfield],part[field]
        errors=validate_prefix_on_manifest(m,formal=True)
        for case in m["cases"]:errors+=validate_prefix_on_external_evidence(m,case,ROOT)
        assert not errors,errors[:5]
        mf=write(ROOT/"queue/manifests"/(stem+".json"),m)
        ap=write(ROOT/"approvals"/(stem+".json"),{
            "schema_version":"hbf-approval-v1","status":"approved","reviewer":"manager",
            "approval_id":stem,"campaign_id":"hbf_arch_v1","phase":m["phase"],
            "configuration_schema_version":m["schema_version"],"manifest_file_sha256":sha(mf),
            "code_commit":newcommit,"allowed_case_ids":[c["case_id"] for c in m["cases"]],
            "case_configuration_sha256":{c["case_id"]:c["configuration_sha256"] for c in m["cases"]},
            "review_note":"All128 source-normalized on cases equal their previously approved physical/scientific policy; current exact off selection independently validated; existing numeric evidence reused.",
            "operational_limits":{"single_dispatcher":True,"max_workers":50,"ram_budget_bytes":192000000000,
                "host_free_floor_bytes":48000000000,"minimum_free_disk_bytes":21474836480}})
        approval=read(ap)
        for case in m["cases"]:assert not approval_errors(m,case,approval,sha(mf))
        keys={c["case_id"]:task_run_key("formal",c["case_id"],sha(mf),c["configuration_sha256"],newcommit) for c in m["cases"]}
        batches.append({"repo":str(ROOT/"releases"/newcommit),"manifest":str(mf),"manifest_sha256":sha(mf),
                        "approval":str(ap),"approval_sha256":sha(ap),"run_keys":keys})
        for c in old["cases"]:
            key=task_run_key("formal",c["case_id"],sha(source),c["configuration_sha256"],oldcommit)
            row=db.execute("SELECT * FROM tasks_v2 WHERE run_key=?",(key,)).fetchone()
            assert row and row["state"]=="pending" and row["attempt"]==0 and row["pid"] is None
            old_pending.append({"case_id":c["case_id"],"run_key":key})
        report.append({"platform":platform,"count":128,"manifest":str(mf),"approval":str(ap),"manifest_sha":sha(mf)})
    assert len(old_pending)==256
    started=[{k:x[k] for k in ["case_id","run_key","attempt","pid","output_dir"]} for x in db.execute(
        "SELECT * FROM tasks_v2 WHERE attempt>0 AND state IN ('running','succeeded')") if x["run_key"] in {
            item["run_key"] for ip in [ROOT/"reports"/("migration_cpu-backport-off-204-paused-1bd-20260925-01_"+p+"_off_inventory.json") for p in ["b200","h100"]] for item in read(ip)["current_cases"]}]
    q=read(ROOT/"queue/dispatcher_status.json");pid=q["pid"]
    start=int((Path("/proc")/str(pid)/"stat").read_text().rsplit(")",1)[1].split()[19])
    plan={"schema_version":"hbf-pending-migration-stage-v1","status":"approved_for_execution",
        "stage":"on","operation_id":OP,"campaign_root":str(ROOT),
        "controller":{"pid":pid,"start_ticks":start,"uid":__import__("os").getuid(),
            "release":str(ROOT/"releases"/"1bd329d83564d65005388d1fc2fea43448521de6")},
        "expected_registry_sha256":sha(ROOT/"queue/batches.json"),"expected_hold_sha256":sha(ROOT/"queue/admission_holds.json"),
        "expected_admission_control_sha256":sha(ROOT/"queue/admission_control.json"),
        "old_pending":old_pending,"companion_hold":[],"started_untouched":started,"new_batches":batches}
    planfile=write(ROOT/"approvals"/(OP+"_plan.json"),plan)
    approval=write(ROOT/"approvals"/(OP+"_operation.json"),{
        "schema_version":"hbf-pending-migration-operation-approval-v1","status":"approved","reviewer":"manager",
        "operation_id":OP,"plan_sha256":sha(planfile),"worker_signals_allowed":False,
        "scope":"Guarded replacement ofexact256neverstartedon cases after assertions ofunchanged science; preserveallstartedattempts."})
    output={"plan":str(planfile),"approval":str(approval),"approval_sha256":sha(approval),"batches":report}
    write(ROOT/"reports"/(OP+"_prepared.json"),output)
    return output

def execute():
    inputs=read(ROOT/"reports"/(OP+"_prepared.json"))
    m=Migration(plan_file=Path(inputs["plan"]),approval_file=Path(inputs["approval"]),expected_approval_sha256=inputs["approval_sha256"])
    stages=[("hold",m.hold_pending),("append",m.append_batches),("retire",m.retire_old),
            ("release",m.release_holds),("final",m.final_inventory)]
    if not Path(str(m.receipts)+"_hold.json").exists():m.preflight()
    for name,fn in stages:
        receipt=Path(str(m.receipts)+"_"+name+".json")
        if receipt.exists():
            assert read(receipt)["operation_id"]==OP
            continue
        fn()
    return read(Path(str(m.receipts)+"_final.json"))

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("action",choices=["prepare","execute"]);args=parser.parse_args()
    print(json.dumps(prepare() if args.action=="prepare" else execute(),indent=2))

