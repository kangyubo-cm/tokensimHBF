"""Bounded controlled-condition exploration, distinct from full-trace serving results."""
from __future__ import annotations
import hashlib,json,subprocess
from pathlib import Path
SCHEMA = "hbf-controlled-exploration-v1"
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def validate_config(cfg, repo):
    if cfg.get("schema_version") != SCHEMA or cfg.get("experiment_scope") != "controlled_conditions_only":
        raise ValueError("exploration must declare controlled-condition scope")
    if cfg.get("non_scientific") is not False:
        raise ValueError("exploration is distinct from infrastructure pilots")
    if cfg.get("approval", {}).get("status") != "approved" or cfg["approval"].get("reviewer") != "manager":
        raise ValueError("exploration configuration has no manager approval")
    if cfg.get("code_commit") != subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip():
        raise ValueError("exploration code commit differs")
    if subprocess.check_output(["git","-C",str(repo),"status","--porcelain"],text=True).strip():
        raise ValueError("exploration source is not frozen")
    if not 1 <= cfg.get("expected_requests",0) <= 2000:
        raise ValueError("controlled request count outside bounded protocol")
    if len(cfg.get("source_configuration_sha256", "")) != 64:
        raise ValueError("source configuration identity missing")
    for item in [*cfg["bound_assets"], {"file":cfg["plan_file"],"sha256":cfg["plan_sha256"]}]:
        if sha(item["file"]) != item["sha256"]:raise ValueError("exploration asset differs: "+item["file"])
    for flag,value in cfg.get("expected_runtime_flags",{}).items():
        if flag not in cfg["argv"] or cfg["argv"][cfg["argv"].index(flag)+1] != value:
            raise ValueError("declared runtime flag differs: "+flag)
    rows=[json.loads(line) for line in Path(cfg["plan_file"]).read_text().splitlines()]
    shape=cfg["controlled_shape"]
    if len(rows)!=cfg["expected_requests"] or any(x["input_length"]!=shape["context_tokens"] or x["output_length"]!=shape["decode_tokens"]+1 or x["timestamp"]!=0 for x in rows):
        raise ValueError("controlled workload differs from declared geometry")
    if not 30 <= cfg.get("timeout_s",0) <= 7200:raise ValueError("exploration needs bounded runtime")


def collect_results(root: Path, report_dir: Path):
    import sqlite3,csv,io,time
    import pyarrow.parquet as pq
    from .contracts.schema import task_run_key
    from .run_case import _atomic_json
    registry=root/"queue/exploration_batches.json"
    if not registry.exists():return None
    data=json.loads(registry.read_text())
    db=sqlite3.connect("file:"+str(root/"queue/tasks.sqlite3")+"?mode=ro",uri=True)
    db.row_factory=sqlite3.Row
    tasks={x["run_key"]:dict(x) for x in db.execute("SELECT * FROM tasks_v2 WHERE mode='exploration'")}
    db.close(); results=[]
    for desc in data["cases"]:
        cfg=json.loads(Path(desc["config"]).read_text())
        key=task_run_key("exploration",cfg["case_id"],desc["config_sha256"],cfg["code_commit"])
        task=tasks.get(key)
        item={"case_id":cfg["case_id"],"run_key":key,"model":cfg["model_id"],"architecture":cfg["architecture_id"],
              "scope":cfg["experiment_scope"],"shape":cfg["controlled_shape"],"state":"waiting","metrics":None}
        if task:
            item["state"]=task["state"];item["output_dir"]=task["output_dir"]
            if task["state"] in {"succeeded","capacity_limited","failed","incomplete_timeout"}:
                out=Path(task["output_dir"]);status=json.loads((out/"status.json").read_text());item["reason"]=status.get("reason")
                if task["state"]=="succeeded":
                    try:
                        identity=json.loads((out/"manifest.json").read_text())
                        assert identity["mode"]=="exploration" and identity["identity"]["pilot_config_sha256"]==desc["config_sha256"]
                        assert identity["identity"]["code_commit"]==cfg["code_commit"]
                        check=json.loads((out/"session_check.json").read_text());assert check["valid"] and status["session_check_valid"]
                        req=pq.read_table(out/"requests.parquet").to_pylist()
                        count=cfg["expected_requests"];outlen=cfg["controlled_shape"]["decode_tokens"]+1
                        assert len(req)==count and len({v["request_id"] for v in req})==count
                        assert all(v["status"]=="succeeded" and v["requested_input_tokens"]==cfg["controlled_shape"]["context_tokens"] and v["produced_output_tokens"]==v["requested_output_tokens"]==outlen and v["completion_s"]>=v["first_token_s"]>=v["arrival_s"] for v in req)
                        span=max(v["completion_s"] for v in req)-min(v["arrival_s"] for v in req)
                        metrics={"completed_requests":count,"output_tokens":count*outlen,"mean_ttft_s":sum(v["ttft_s"] for v in req)/count,
                                 "mean_tpot_s":sum(v["tpot_s"] for v in req)/count,"controlled_output_tokens_per_s":count*outlen/span}
                        runtime=json.loads((out/"runtime.json").read_text());metrics["host_wall_s"]=runtime["wall_time_s"]
                        names=["logical_weight_read_bytes","logical_kv_read_bytes","logical_state_read_bytes","physical_page_read_bytes","physical_page_write_bytes","cache_hits","cache_misses","dirty_writebacks"]
                        counters=pq.read_table(out/"counters.parquet",columns=["sequence","replica_id","rank_id","name","payload_json"],filters=[("name","in",names)]).to_pylist()
                        latest={}
                        for v in counters:
                            payload=json.loads(v["payload_json"]);exact=(payload.get("counters") or {}).get(v["name"],payload.get("value"))
                            latest[(v["replica_id"],v["rank_id"],v["name"])]=exact
                        for name in names:
                            values=[v for (_,_,n),v in latest.items() if n==name and isinstance(v,(int,float))]
                            metrics[name]=sum(values) if values else None
                        item.update(state="reviewed",metrics=metrics,reviewer="automated_independent_review")
                    except Exception as exc:item.update(state="review_failed",reason=str(exc))
        results.append(item)
    counts={}
    for item in results:counts[item["state"]]=counts.get(item["state"],0)+1
    summary={"schema_version":"hbf-exploration-results-v1","scope":"controlled_conditions_only_not_full_trace",
             "updated_epoch_s":time.time(),"case_count":len(results),"counts":counts,"cases":results}
    report_dir.mkdir(parents=True,exist_ok=True);_atomic_json(report_dir/"exploration_summary.json",summary)
    fields=["case_id","model","architecture","state","completed_requests","output_tokens","mean_ttft_s","mean_tpot_s","controlled_output_tokens_per_s","host_wall_s","physical_page_read_bytes","physical_page_write_bytes","reason"]
    output=io.StringIO();w=csv.DictWriter(output,fieldnames=fields,extrasaction="ignore");w.writeheader()
    for x in results:w.writerow({**x,**(x.get("metrics") or {})})
    target=report_dir/"exploration_case_results.csv";tmp=target.with_suffix(".tmp");tmp.write_text(output.getvalue());tmp.replace(target)
    return summary
