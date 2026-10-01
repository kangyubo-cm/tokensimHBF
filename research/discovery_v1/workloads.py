"""Source-derived short discovery workloads; no Cartesian product or random arrivals."""
from __future__ import annotations
import copy, hashlib, json, math
from pathlib import Path

CONTEXTS = {"32K":32768,"96K":98304,"256K":262144,"512K":524288,"1M":1048576}
NATIVE_LIMITS = {"M2":262144,"M6_KIMI_K3":1048576}

def axis_points(reduced=True):
    contexts=[32768,262144,1048576] if reduced else list(CONTEXTS.values())
    qps=[1,4,16,64] if reduced else [.5,1,2,4,8,16,32,64]
    points={}
    for context in contexts:points[(context,4)]={"context_tokens":context,"qps":4,"axes":["context"]}
    for rate in qps:
        key=(262144,rate)
        if key in points:points[key]["axes"].append("qps")
        else:points[key]={"context_tokens":262144,"qps":rate,"axes":["qps"]}
    return list(points.values())

def contiguous_slice(path,count=64,start_source_s=600,max_output_allowed=None):
    if count<2:raise ValueError("arrival discovery needs at least two real requests")
    records=[]
    with Path(path).open() as stream:
        for ordinal,line in enumerate(stream):
            row=json.loads(line)
            original=float(row.get("source_timestamp",row["timestamp"]))
            if not records and original<start_source_s:continue
            if max_output_allowed is not None and row["output_length"]>max_output_allowed:
                records=[] # choose the NEXT complete continuous window; never remove an internal request
                continue
            row["discovery_source_ordinal"]=ordinal
            row["discovery_original_timestamp"]=float(row["timestamp"])
            row["discovery_original_input_length"]=row["input_length"]
            row["discovery_original_output_length"]=row["output_length"]
            records.append(row)
            if len(records)==count:break
    if len(records)!=count:raise ValueError("source continuous window has insufficient requests")
    assert all(b["discovery_source_ordinal"]==a["discovery_source_ordinal"]+1 for a,b in zip(records,records[1:]))
    return records

def transform_context(records,total_context_tokens,source_sha):
    """Same multiplicative input scale, original outputs, total input+output bound.

    The trace provides lengths/block identities, not token text. Added padding
    block identities are deterministic and explicitly marked; accuracy is not studied.
    """
    if any(r["output_length"]>=total_context_tokens for r in records):
        raise ValueError("context bound cannot hold original output; never truncate output")
    scale=min((total_context_tokens-r["output_length"])/r["input_length"] for r in records)
    result=[]
    for original in records:
        row=copy.deepcopy(original)
        n=max(1,math.floor(original["input_length"]*scale))
        row["input_length"]=n
        hashes=list(original.get("hash_ids",[]));blocks=(n+15)//16
        hashes=hashes[:blocks]
        for i in range(len(hashes),blocks):
            seed=f"discovery-padding-v1|{source_sha}|{original['discovery_source_ordinal']}|{i}"
            hashes.append(int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8],"big"))
        row["hash_ids"]=hashes
        row["discovery_input_scale"]=scale
        row["discovery_context_transform"]="same_input_scale_keep_original_output"
        result.append(row)
    assert max(r["input_length"]+r["output_length"] for r in result)<=total_context_tokens
    return result,scale

def transform_arrival(records,qps,pattern="original",burst_size=8):
    if qps<=0 or pattern not in {"original","smooth","bursty"}:raise ValueError("invalid arrival policy")
    n=len(records);first=float(records[0]["discovery_original_timestamp"])
    span=float(records[-1]["discovery_original_timestamp"])-first
    if pattern=="original" and span<=0:raise ValueError("zero-span source cannot define original QPS curve")
    out=[]
    for i,original in enumerate(records):
        row=copy.copy(original)
        if pattern=="original":time=(float(original["discovery_original_timestamp"])-first)*(n-1)/(qps*span)
        elif pattern=="smooth":time=i/qps
        else:time=(i//burst_size)*burst_size/qps
        row["timestamp"]=time;row["discovery_arrival_pattern"]=pattern;out.append(row)
    return out,{"mean_qps":qps,"measurement_arrival_window_s":n/qps,"arrival_last_s":out[-1]["timestamp"],"burst_size":burst_size if pattern=="bursty" else None,"order_preserved":True,"original_gap_ratios_preserved":pattern=="original"}

def write_jsonl(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w") as stream:
        for row in rows:stream.write(json.dumps(row,separators=(",",":"))+"\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()

def build(root,source,count=64,start_source_s=600,reduced=True):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);source=Path(source)
    source_sha=hashlib.sha256(source.read_bytes()).hexdigest()
    raw=contiguous_slice(source,count,start_source_s,max_output_allowed=32767)
    slice_sha=write_jsonl(root/"inputs/thinking_contiguous_original.jsonl",raw)
    points=axis_points(reduced)
    for pattern in ["smooth","bursty"]:points.append({"context_tokens":262144,"qps":4,"axes":["burstiness"],"arrival_pattern":pattern})
    plans={};case_rows=[]
    for point in points:
        context=point["context_tokens"];qps=point["qps"];pattern=point.get("arrival_pattern","original")
        key=(context,qps,pattern)
        contextual,scale=transform_context(raw,context,source_sha)
        rows,arrival=transform_arrival(contextual,qps,pattern)
        tag=f"c{context}-q{qps:g}-{pattern}"
        path=root/"inputs"/(tag+".jsonl");digest=write_jsonl(path,rows)
        external_parents=sorted({str(x["parent_chat_id"]) for x in raw if x.get("parent_chat_id",-1)!=-1 and x["parent_chat_id"] not in {r["chat_id"] for r in raw}})
        for model in NATIVE_LIMITS:
            case_rows.append({"case_id":f"discovery-v1-{model.lower()}-a1-thinking-{tag}","model_key":model,"display_model":"M6" if model=="M6_KIMI_K3" else model,"architecture":"A1","source_trace":"thinking","stage":"extremes_first" if reduced else "expanded_one_axis","axes":point["axes"],"context_tokens":context,"context_definition":"maximum_input_plus_original_output","native_context_limit":NATIVE_LIMITS[model],"synthetic_stress":context>NATIVE_LIMITS[model],"workload_context_transformed":True,"input_scale":scale,"output_lengths_unchanged":True,"QPS":qps,"arrival_pattern":pattern,"arrival":arrival,"request_count":len(rows),"input_tokens":sum(x["input_length"] for x in rows),"output_tokens":sum(x["output_length"] for x in rows),"source_selection":"first continuous64-request window after600s with output fitting smallest32K context; no internal request deletion", "source_plan":str(source),"source_plan_sha256":source_sha,"base_slice_sha256":slice_sha,"source_start_ordinal":raw[0]["discovery_source_ordinal"],"source_end_ordinal":raw[-1]["discovery_source_ordinal"],"plan_file":str(path),"plan_sha256":digest,"request_order_preserved":True,"session_ids_and_parent_ids_preserved":True,"parents_outside_slice":external_parents,"session_reactivation_study":False,"prefix_cache":False,"science_result_required_from_simulator":True,"model_adapter_status":"requires_validated_model_and_capacity_aware_deployment_binding","formal_full_trace":False,"host_time_budget_s":900,"timeout_is_incomplete_not_performance_success":True,"long_point_must_not_block_other_queue_cases":True})
    manifest={"schema":"tokensimhbf-discovery-axes-v1","no_cartesian_product":True,"shared_256K_4QPS_deduplicated":True,"reduced_axes":reduced,"unique_axes_per_model":len(axis_points(reduced)),"burst_pairs_per_model":2,"total_unique_cases":len(case_rows),"main_matrix_separate":{"models":["M1","M2","M3","M4","M5","M6_KIMI_K3"],"architectures":["A1","A3"],"traces":["thinking","traceA","traceB","coder"],"total":48,"M1_M3_M4_owned_externally":True},"execution_order":"32K and256K anchors, QPS extremes, paired burstiness, then1M with time budget; failed/slow points do not block later points", "cases":case_rows,"refinement":"only measured cliff neighbors; no automatic expansion without useful signal","oneM_not_model_accuracy_claim":True}
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return manifest
