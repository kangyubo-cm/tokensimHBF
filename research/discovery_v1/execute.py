"""Execute one frozen discovery point using the original simulator and validate it."""
import argparse, json, os, subprocess, sys
from pathlib import Path
from .queue import save

def result_check(output, discovery):
    out=Path(output)/"simulator"
    status=json.loads((out/"status.json").read_text())
    if status["state"]!="succeeded":raise ValueError("simulator did not complete: "+str(status))
    rows=[json.loads(line) for line in (out/"requests.jsonl").read_text().splitlines()]
    summary=json.loads((out/"summary.json").read_text())
    # The simulator itself checks completion and input/output totals. Independently
    # verify its completed request stream and keep every fine-grained aggregate.
    if len(rows)!=discovery["request_count"]:raise ValueError("request stream count mismatch")
    streams=["dynamic_batch_windows.jsonl","operator_windows.jsonl","memory_link_windows.jsonl","counter_windows.jsonl","capabilities.jsonl"]
    for name in streams:
        if not (out/name).is_file():raise ValueError("missing scientific stream "+name)
    plan=[json.loads(x) for x in Path(discovery["plan_file"]).read_text().splitlines()]
    if sum(x["output_length"] for x in plan)!=discovery["output_tokens"]:raise ValueError("output plan was altered")
    if sum(x["input_length"] for x in plan)!=discovery["input_tokens"]:raise ValueError("input plan was altered")
    report={"state":"reviewed_discovery_complete","request_count":len(rows),"outputs_untruncated":True,"stream_files":streams,"discovery_is_transient_not_steady_state":True,"native_accuracy_claim":False,"synthetic_stress":discovery["synthetic_stress"],"simulator_summary":summary}
    save(Path(output)/"review.json",report)
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument("--case",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    out=Path(a.output);discovery=json.loads(Path(a.case).read_text());binding=json.loads((out/"model_binding.json").read_text())
    base=json.loads(Path(binding["base_case_file"]).read_text())
    base["case_id"]=discovery["case_id"];base["code"]["commit"]=binding["adapter_commit"]
    base["trace"]={"id":"thinking","trace_id":"thinking","plan_file":discovery["plan_file"],"plan_sha256":discovery["plan_sha256"],"source_sha256":discovery["source_plan_sha256"],"request_count":discovery["request_count"],"input_tokens":discovery["input_tokens"],"output_tokens":discovery["output_tokens"],"arrival_window_s":discovery["arrival"]["measurement_arrival_window_s"],"arrival_last_s":discovery["arrival"]["arrival_last_s"],"target_qps_node":discovery["QPS"],"open_loop":True,"discovery":discovery}
    base["serving"].update(target_qps_node=discovery["QPS"],max_context_tokens=discovery["context_tokens"],prefix_cache=False)
    base["smoke_expected"]={"request_count":discovery["request_count"],"input_tokens":discovery["input_tokens"],"output_tokens":discovery["output_tokens"]}
    base["runtime"].pop("host_execution",None)
    save(out/"simulator_case.json",base)
    cmd=[binding["python"],"-m","research.hbf_campaign.static_p1.run","--case",str(out/"simulator_case.json"),"--output",str(out/"simulator"),"--repo",binding["code_root"]]
    subprocess.run(cmd,cwd=binding["code_root"],check=True)
    result_check(out,discovery)
if __name__=="__main__":main()
