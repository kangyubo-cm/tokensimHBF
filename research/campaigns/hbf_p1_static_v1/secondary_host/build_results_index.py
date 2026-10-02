"""Build a readable, machine-readable index of verified final56 results."""
import collections
import datetime
import json
import pathlib

ROOT = pathlib.Path("/home/kyb/HBFidea/session2/results/final56_archive_v1")
TRACES = ("thinking", "traceA", "traceB", "coder")
MODELS = ("M1", "M3", "M4", "M5", "M6", "M7", "M8")
ARCHS = ("A1", "A3")

def read(path):
    return json.loads(pathlib.Path(path).read_text())

def reviewed_ids():
    ids = set()
    for path in (ROOT / "reviews").glob("*.json"):
        try:
            data = read(path)
        except (OSError, ValueError):
            continue
        if data.get("independent_review") == "passed":
            ids.add(data["case_id"])
        for row in data.get("cases", []):
            if row.get("independent_review", row.get("review")) == "passed":
                ids.add(row["case_id"])
    return ids

def latency_summary(result):
    post = result / "postcheck.json"
    if post.is_file():
        cached = read(post).get("latency_s")
        if cached:
            return cached
    values = {key: [] for key in ("ttft_s", "tpot_s", "e2e_s")}
    with (result / "requests.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            for key in values:
                if row.get(key) is not None:
                    values[key].append(row[key])
    def quantile(seq, prob):
        if not seq:
            return None
        seq.sort()
        index = (len(seq) - 1) * prob
        low = int(index)
        return seq[low] + (seq[min(low + 1, len(seq) - 1)] - seq[low]) * (index - low)
    return {key: {"p50": quantile(seq, 0.5), "p90": quantile(seq, 0.9)}
            for key, seq in values.items()}

def build():
    reviews = reviewed_ids()
    candidates = collections.defaultdict(list)
    for path in (ROOT / "receipts").glob("*.json"):
        try:
            receipt = read(path)
        except (OSError, ValueError):
            continue
        cid = receipt.get("case_id")
        if cid not in reviews:
            continue
        key = (receipt.get("model"), receipt.get("architecture"), receipt.get("trace"))
        if key[0] not in MODELS or key[1] not in ARCHS or key[2] not in TRACES:
            continue
        source = receipt.get("source")
        result = (ROOT / "primary" / source / cid) if source else (ROOT / "secondary" / cid)
        if not (result / "summary.json").is_file():
            continue
        priority = 0 if key[0] == "M4" and source == "old_p1" else 0 if key[0] in ("M1", "M3") and key[2] == "coder" and source == "coder_bundle" else 0 if not source else 1
        candidates[key].append((priority, path, result, receipt))
    complete = []
    for key, options in candidates.items():
        _, receipt_path, result, receipt = min(options, key=lambda x: (x[0], str(x[1])))
        summary = read(result / "summary.json")
        case = read(result / "case.json")
        assert case["model"]["id"] == key[0] and case["architecture"]["id"] == key[1]
        assert case["trace"]["id"] == key[2] and summary["state"] == "succeeded"
        complete.append({
            "model": key[0], "architecture": key[1], "trace": key[2],
            "case_id": case["case_id"], "code_commit": case["code"]["commit"],
            "configuration_sha256": case["configuration_sha256"],
            "requests": summary["requests"], "input_tokens": summary["input_tokens"],
            "output_tokens": summary["output_tokens"],
            "virtual_duration_s": summary["virtual_duration_s"],
            "output_tokens_per_simulated_s": summary["output_tokens"] / summary["virtual_duration_s"],
            "host_wall_s": summary["wall_s"],
            "latency_s": latency_summary(result),
            "archive_result": str(result), "archive_receipt": str(receipt_path),
            "independent_review": "passed",
        })
    order = {x: i for i, x in enumerate(MODELS)}
    complete.sort(key=lambda x: (order[x["model"]], ARCHS.index(x["architecture"]), TRACES.index(x["trace"])))
    stamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
    manifest = {
        "generated_beijing": stamp, "formal_target": 56,
        "canonical_complete": len(complete), "cases": complete,
        "archive_root": str(ROOT),
        "lab_backup_root": "/mnt/n0n1/kyb/tokensimHBF_final56_20260929",
        "note": "Lab backup synchronization is separate; do not infer remote verification from local receipts.",
    }
    (ROOT / "results_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    lines = [
        "# tokensimHBF final56 已完成实验索引",
        "",
        "生成时间（北京时间）：" + stamp,
        "",
        f"正式目标 56 项；已完整归档且独立复核 {len(complete)} 项。未完成项不能计作成功。",
        "",
        "本机完整结果根目录：" + str(ROOT),
        "",
        "实验室大文件备份目标：/mnt/n0n1/kyb/tokensimHBF_final56_20260929（复制和校验状态另见同步记录）。",
        "",
        "所有结果均来自模拟器；B200、节点总 4 QPS、prefix 关闭、完整官方 trace。GC 延迟/寿命结论不在本轮性能结果中。",
        "",
        "| 模型 | 架构 | trace | 请求 | 输出 token | 模拟吞吐 token/s | TTFT p50 / p90 ms | TPOT p50 / p90 ms | E2E p50 / p90 s | 本机结果目录 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in complete:
        relative = pathlib.Path(item["archive_result"]).relative_to(ROOT)
        latency = item["latency_s"]
        def pair(name, factor):
            metrics = latency.get(name) or {}
            a, b = metrics.get("p50"), metrics.get("p90")
            return "not_modeled" if a is None or b is None else f"{a * factor:.2f} / {b * factor:.2f}"
        lines.append("| {model} | {architecture} | {trace} | {requests:,} | {output_tokens:,} | {output_tokens_per_simulated_s:,.2f} | {ttft} | {tpot} | {e2e} | {path} |".format(
            **item, ttft=pair("ttft_s", 1000), tpot=pair("tpot_s", 1000),
            e2e=pair("e2e_s", 1), path=relative))
    lines.extend([
        "",
        "完整字段、case ID、精确代码 commit、配置哈希、输入 token、虚拟时长及校验收据见 results_manifest.json；每个结果目录包含 case、summary、requests、时间窗、rank/shard 和 postcheck 文件（若该旧版本生成了 postcheck）。",
        "",
        "已有完整 Git 历史 bundle、两份匹配哈希的 native 二进制和四条输入计划保存在 code/ 与 inputs/。原服务器结果保留，本地归档不会删除原件。",
    ])
    (ROOT / "COMPLETED_RESULTS.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"complete": len(complete), "by_model": dict(collections.Counter(x["model"] for x in complete)),
                      "report": str(ROOT / "COMPLETED_RESULTS.md")}, ensure_ascii=False))

if __name__ == "__main__":
    build()
