#!/usr/bin/env python3
"""Build the dated release evidence, charts, validation page and offline HTML."""
from __future__ import annotations
import argparse
import csv
import hashlib
import html
from importlib import metadata
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess

REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO.parent
OUT = REPO / "docs/release"
METRICS = ("ttft", "tpot", "e2e")
STATS = ("mean", "p50", "p90", "p99", "max")
LABELS = {
    "azure_code_s600_n300_x4": "Azure Code / scale 4",
    "azure_conv_s600_n400_x1": "Azure Conv / scale 1",
    "azure_conv_s600_n400_x2": "Azure Conv / scale 2",
    "coder_s600_n300_x12": "Coder / scale 12",
    "sharegpt_n300_r10": "ShareGPT / r10",
    "sharegpt_n300_r4": "ShareGPT / r4",
    "thinking_s600_n150_x4": "Thinking / scale 4",
    "traceA_s600_n400_x4": "Trace A / scale 4",
    "traceA_s600_n400_x8": "Trace A / scale 8",
    "traceB_s600_n800_x8": "Trace B / scale 8",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def percentages(summary):
    result = {m: statistics.mean(abs(r[m]["mean"]["rel_err"]) for r in summary.values()) * 100 for m in METRICS}
    result["throughput"] = statistics.mean(abs(r["output_tok_per_s"]["rel_err"]) for r in summary.values()) * 100
    return result


def make_plots(summary, before, repeat):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.patches import Rectangle
    import numpy as np
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "svg.fonttype": "none", "svg.hashsalt": "tokensimHBF-20260924"})
    names = list(summary)
    values = np.array([[100 * r[m]["mean"]["rel_err"] for m in METRICS] +
                       [100 * r["output_tok_per_s"]["rel_err"]] for r in summary.values()])
    cmap = LinearSegmentedColormap.from_list("errors", ["#225c91", "#edf5f5", "#fff8ec", "#bd5b27"])
    fig, ax = plt.subplots(figsize=(11.8, 6.7), facecolor="#fbfcfd")
    limit = max(6, math.ceil(abs(values).max() * 1.1))
    ax.imshow(values, cmap=cmap, norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect="auto")
    ax.set_xticks(range(4), ["TTFT mean", "TPOT mean", "E2E mean", "Output throughput"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(names)), [LABELS.get(n, n) for n in names])
    ax.tick_params(length=0, pad=12)
    for y in range(len(names)):
        for x in range(4):
            value = values[y, x]
            ax.text(x, y, f"{value:+.2f}%", ha="center", va="center",
                    color="white" if abs(value) > limit * .73 else "#193144",
                    weight="bold", fontsize=12)
            if abs(value) > 5:
                ax.add_patch(Rectangle((x-.49, y-.49), .98, .98, fill=False,
                                       linewidth=1.8, edgecolor="#b44721"))
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.suptitle("tokensimHBF  |  Signed error across all 10 scenarios", x=.035, ha="left",
                 fontsize=19, fontweight="bold", color="#122c3d")
    fig.text(.035, .052, "Qwen3-8B BF16 · RTX A6000 · vLLM 0.24.0 · matched successful requests",
             color="#466175", fontsize=10)
    fig.text(.035, .022, "Error = (simulation - real) / real. Outlined cells exceed 5%. Scenario means, not per-request MAPE.",
             color="#466175", fontsize=9)
    fig.subplots_adjust(left=.265, right=.98, top=.82, bottom=.12)
    for suffix in ("svg", "png"):
        fig.savefig(OUT / "assets" / f"accuracy-overview.{suffix}", dpi=180,
                    metadata={"Date": None} if suffix == "svg" else None)
    plt.close(fig)
    key = "thinking_s600_n150_x4"
    errors = [100 * before[key]["ttft"]["p90"]["rel_err"], 100 * summary[key]["ttft"]["p90"]["rel_err"],
              100 * repeat[key]["ttft"]["p90"]["rel_err"]]
    fig, ax = plt.subplots(figsize=(10.5, 4.8), facecolor="#fbfcfd")
    ax.set_facecolor("#fbfcfd")
    ax.bar(range(3), errors, color=["#a8b6c1", "#087f76", "#356d9f"], width=.55)
    ax.axhline(0, color="#6f8594", linewidth=.9)
    for threshold in (-5, 5):
        ax.axhline(threshold, color="#b5773a", linewidth=1, linestyle=(0, (4, 4)), alpha=.8)
    for i, value in enumerate(errors):
        ax.text(i, value + (.7 if value >= 0 else -.8), f"{value:+.2f}%",
                ha="center", va="bottom" if value >= 0 else "top", weight="bold", fontsize=15)
    ax.set_xticks(range(3), ["Previous model", "Current model", "Second real-run reference"])
    ax.set_ylabel("TTFT P90 relative error (%)")
    ax.set_ylim(-6, max(errors)+3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Thinking workload: the P90 correction", loc="left", fontsize=18, weight="bold", pad=16)
    fig.text(.08, .022, "Same serving constants. Independent synthetic operator data; no request-latency target fitted. Dashed: ±5%.",
             fontsize=9, color="#466175")
    fig.tight_layout(rect=(0, .06, 1, 1))
    for suffix in ("svg", "png"):
        fig.savefig(OUT / "assets" / f"p90-correction.{suffix}", dpi=180,
                    metadata={"Date": None} if suffix == "svg" else None)
    plt.close(fig)


def build_validation(summary, errors):
    rows, failed, per_request = [], [], []
    for name, report in summary.items():
        cells = [LABELS.get(name, name), str(report["matched"])]
        cells += [f'{100*report[m]["mean"]["rel_err"]:+.2f}%' for m in METRICS]
        cells += [f'{100*report["output_tok_per_s"]["rel_err"]:+.2f}%']
        rows.append("| " + " | ".join(cells) + " |")
        for key in report["acceptance"]["failed_checks"]:
            if key == "sample_integrity":
                failed.append(f"| {LABELS.get(name,name)} | 样本完整性 | 真实断流1条，保留失败 | — |")
            elif "." in key:
                metric, stat = key.split(".")
                if metric in METRICS:
                    r = report[metric][stat]
                    failed.append(f'| {LABELS.get(name,name)} | {key} | {100*r["rel_err"]:+.3f}% | {r["sim"]-r["real"]:+.6f} |')
        per_request.append("| " + LABELS.get(name,name) + " | " +
                           " | ".join(f'{100*report[m]["mean_abs_per_request_err"]:.2f}%' for m in METRICS) + " |")
    request_averages = {m: statistics.mean(r[m]["mean_abs_per_request_err"] for r in summary.values())*100 for m in METRICS}
    text = f"""# 真机验证：结果、方法与边界

[发布入口](README.md) · [使用指南](user-guide.md) · [发布说明](release-notes.md)

## 1. 可以引用的结果

验证范围：**Qwen3-8B BF16 / 单张RTX A6000 / vLLM 0.24.0 / 10个场景**。3750条计划请求，3749条成功匹配；traceB有1条真实断流，未删除失败状态。

| 汇总指标 | 场景等权平均绝对相对误差 |
| --- | ---: |
| TTFT均值 | {errors['ttft']:.2f}% |
| TPOT均值 | {errors['tpot']:.2f}% |
| E2E均值 | {errors['e2e']:.2f}% |
| 输出吞吐 | {errors['throughput']:.2f}% |

公式：先对每个场景计算（模拟均值−真实均值）/真实均值，取绝对值，再对10个场景等权平均。吞吐同理。**这是场景均值误差，不是逐请求MAPE，也不是每个指标的最大误差。** 逐请求MAPE按场景等权汇总分别为TTFT {request_averages['ttft']:.2f}%、TPOT {request_averages['tpot']:.2f}%、E2E {request_averages['e2e']:.2f}%，完整值在后文。

![全部10场景的均值与吞吐误差](assets/accuracy-overview.svg)

| 场景 | 匹配请求 | TTFT均值误差 | TPOT均值误差 | E2E均值误差 | 吞吐误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
""" + "\n".join(rows) + """

负数表示模拟偏快。描边表示绝对误差超过5%，没有删除超线场景。这10组是保存的有限请求计划，不是完整两小时生产trace的全量复现；名称中的scale以计划时间戳为准。

## 2. P90修复案例

thinking的TTFT P90从18.813秒真机/21.801秒模拟（+15.88%），改善到18.866秒模拟（+0.28%）；平均TTFT误差为−1.72%，P99为+0.75%，最大值为+0.63%。另一轮150请求真机对照的P90为−0.43%。

![thinking P90修复及另一轮真机对照](assets/p90-correction.svg)

一个占用大量KV的请求晚完成约3.29秒，推迟后续准入。相同真实batch下的attention成本估计跨过了活跃执行波次的跳变边界，原lognormal测量对长短混合分布覆盖也不足。修正分层插值域并补648个独立合成双峰样本后，该请求晚结束量约0.35秒。服务常数保持不变，真实请求耗时没有写回预测表。

这条历史曲线比较的是本项目的前期适配版本与当前版本，不是原版TokenSim在同一条件下的直接跑分。该场景P50仍有残差，不能只引用P90代替完整结果。

## 3. 测试到底怎么做

### 配置一致性

- BF16、block size 16、8192 token预算、256请求上限、最大context 32768；记录prefix cache、图捕获与框架版本。
- 每个原始server日志实际KV池为193376 token / 12086块，按对应日志校验；scheduled模式另保留null block。相同显存利用比例不代表相同的可用KV容量。
- v6测量包声明图捕获大小、几何与测量域，域外/缺表显式回退；核心没有按A6000名字打补丁。

### 工作负载与计时

- 两组ShareGPT、三组Azure、五组Qwen结构化trace计划，覆盖不同到达率、长度与prefix复用。
- 客户端依据块哈希确定性构造token IDs，保留所选计划的长度与共享前缀关系；不是原始业务文本内容的还原。固定输出长度，核对completion_tokens。
- 输入准备在计时前完成；模拟按实际send_offset回放，保留请求ID和失败负载。TTFT/E2E含客户端可见时间，TPOT按首末token和输出数量计算。
- 本轮是Dense模型验证，不能据此证明真实MoE门控、语义内容或所有新架构准确。

### 校准和验证分开

- 服务输出常数只在ShareGPT r4/r10确定。每步附加开销依据独立受控单步证据，不用整机排队残差强行拟合。
- 固定参数：step overhead=0；输出13.791142ms + 每并发136.881179us；scheduled、本地KV、lag1、vLLM graph sizes、ragged、vllm_runtime_v6。
- 280个uniform、1272个独立合成ragged、108个矩形attention点；192个通过形状/层序检查的真实step提取131个GEMM点。
- 双峰repeat0训练、repeat1不同排列324点留出，比例MAPE从5.50%降到1.03%；是同分布族留出排列，不冒称完全未知形状泛化。
- 真实关键shape用于诊断/验证，没有导入训练。部分评估负载已参与问题定位，因此不是严格未见过的盲测。

### 检查什么

请求长度/数量，失败/缺失/重复ID，实际KV容量，吞吐，TTFT/TPOT/E2E的mean/P50/P90/P99/max及CDF；按步导出计算组成与KV/排队行为。一个均值正确不能代替整条分布正确。

## 4. 环境与适用范围

旧10组中6组有连续频率/功率，4组只有前后快照；结束快照达到86–87°C，缺少完整限频原因。新监控已实际运行：短形状验证未观察到热限制、观察到功率限制；较长合成采样最高85°C，观察到热/功率限制。配对比率减轻共同条件影响，但不证明没有DVFS影响。

重复性好不等于没有系统偏差。当前数据代表所测机器/软件/负载条件，不保证其他同型号服务器，也不能将所有残差归咎硬件。

**本轮完整真机对齐验证的是GPU本地KV serving路径，不是HBF实体硬件。** 新硬件、MLA/混合/线性架构、能耗与复杂争用仍须各自验证。HBF等新设备的推演应明确参数来源与假设。

## 5. 严格验收与全部未过项

均值加吞吐并要求样本完整：6/10组；论文E2E分位数加吞吐口径：7/10；三类时延mean/P50/P90/P99/max加吞吐全部通过：2/10。它们是不同口径。允许保留的小偏差仍写在失败清单中。

| 场景 | 未过项 | 相对误差/状态 | 绝对时延差（秒） |
| --- | --- | ---: | ---: |
""" + "\n".join(failed) + """

## 6. 逐请求误差

每组先对成功匹配请求计算绝对相对误差，再平均；TPOT排除没有token间隔的单输出请求。这比场景均值误差更容易暴露请求之间的偏移，不能与前面的均值MARE混用。

| 场景 | TTFT逐请求MAPE | TPOT逐请求MAPE | E2E逐请求MAPE |
| --- | ---: | ---: | ---: |
""" + "\n".join(per_request) + """

## 7. 可复现证据

- [原始汇总快照](evidence/accuracy-summary.json)：分位数、逐请求误差汇总、CDF距离/分位点与完整失败项。
- [另一轮真机对照](evidence/repeat-summary.json)。
- [全部160个数值检查CSV](evidence/all-metrics.csv)、[10场景均值CSV](evidence/scenario-means.csv)。
- [发布清单与来源](evidence/release-manifest.json)、[代码身份清单](evidence/code-manifest.sha256)。
- 工作区原始计划、请求输出、run_manifest和测量在相邻validation/realhw下；这里是汇总快照，不含权重或完整原始数据包。

277项完整测试与8/8 main已有字段一致是实现/回归证据，不替代精度验证。复现命令见[使用指南](user-guide.md#7-复现本次真机对照)；严格未过时返回2是预期。
"""
    (OUT / "validation.md").write_text(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", type=Path, default=WORKSPACE / "validation/realhw/sim/diverse_ragged_20260924/summary.json")
    ap.add_argument("--repeat", type=Path, default=WORKSPACE / "validation/realhw/sim/diverse_ragged_recheck_20260924/summary.json")
    ap.add_argument("--before", type=Path, default=WORKSPACE / "validation/realhw/sim/independent_calibration_20260924/summary.json")
    args = ap.parse_args()
    summary, repeat, before = [json.loads(p.read_text()) for p in (args.summary, args.repeat, args.before)]
    if len(summary) != 10 or sum(r["matched"] for r in summary.values()) != 3749:
        raise ValueError("This dated release requires the declared 10-scenario snapshot; revise release text for another campaign.")
    for folder in ("assets", "evidence"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    for source, name in ((args.summary, "accuracy-summary.json"), (args.repeat, "repeat-summary.json"), (args.before, "previous-summary.json")):
        (OUT / "evidence" / name).write_bytes(source.read_bytes())
    errors = percentages(summary)
    with (OUT / "evidence/all-metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scenario", "metric", "statistic", "real", "simulation", "signed_relative_error", "within_5_percent"])
        for name, r in summary.items():
            for metric in METRICS:
                for stat in STATS:
                    x = r[metric][stat]
                    writer.writerow([name, metric, stat, x["real"], x["sim"], x["rel_err"], abs(x["rel_err"]) <= .05])
            x = r["output_tok_per_s"]
            writer.writerow([name, "output_tok_per_s", "aggregate", x["real"], x["sim"], x["rel_err"], abs(x["rel_err"]) <= .05])
    with (OUT / "evidence/scenario-means.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scenario", "matched", "ttft_mean_error_pct", "tpot_mean_error_pct", "e2e_mean_error_pct", "throughput_error_pct", "sample_complete"])
        for name, r in summary.items():
            writer.writerow([name, r["matched"], *[100*r[m]["mean"]["rel_err"] for m in METRICS],
                             100*r["output_tok_per_s"]["rel_err"], r["sample_integrity"]["passed"]])
    make_plots(summary, before, repeat)
    build_validation(summary, errors)
    files = [REPO / "benchmark.py", REPO / "requirements.txt"]
    for directory in ("TokenSim", "util", "tests"):
        files += list((REPO / directory).rglob("*.py"))
    for directory in ("models", "devices", "topologies"):
        files += list((REPO / "data" / directory).rglob("*.yaml"))
    files += [REPO / "data/clusters/1_a6000/vllm024_qwen3_8b_independent_calibrated.json"]
    files += [p for p in (REPO / "data/operator_data/rtx_a6000/vllm_runtime_v6").rglob("*") if p.is_file()]
    unique = sorted(set(files))
    identity = "\n".join(f"{sha(p)}  {p.relative_to(REPO).as_posix()}" for p in unique) + "\n"
    (OUT / "evidence/code-manifest.sha256").write_text(identity)
    git = lambda *args: subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()
    versions = {pkg: metadata.version(pkg) for pkg in ("numpy", "simpy", "pydantic", "PyYAML", "pyarrow", "matplotlib")}
    manifest = {
        "product": "tokensimHBF", "snapshot_date": "2026-09-24", "status": "local_research_preview",
        "public_release_created": False, "display_name_only": True,
        "upstream_main": "a94554a0bc10053da4d6306008fee3d982280f1c",
        "upstream_hbf": "0b8d75184f404ab95b69dc0e003ad5623946db0d",
        "git_head": git("rev-parse", "HEAD"), "merge_head": git("rev-parse", "MERGE_HEAD"),
        "code_identity": {"file": "code-manifest.sha256", "sha256": sha(OUT / "evidence/code-manifest.sha256"),
                          "files": len(unique), "scope": "runtime, tests, model/device/topology YAML, selected cluster and v6 operator package; not a full source archive"},
        "evidence": [{"path": str(p.relative_to(WORKSPACE)), "sha256": sha(p)} for p in (args.summary, args.repeat, args.before)],
        "runtime_environment": {"python": platform.python_version(), "packages": versions},
        "reference_environment": {"model": "Qwen3-8B", "dtype": "bf16", "gpu": "RTX A6000", "vllm": "0.24.0"},
        "scenarios": 10, "planned_requests": 3750, "matched_requests": 3749,
        "scenario_mean_absolute_relative_error_percent": errors,
        "last_runtime_verification": {"unit_tests_passed": 277, "main_existing_field_parity_cases": 8,
                                     "source": "validation/runs/wave_fix_20260924; runtime unchanged in this documentation release"},
        "interpretation": "Scenario-mean errors are not per-request MAPE. Residuals and one real failure remain. HBF silicon and all architectures are not covered.",
    }
    dump(OUT / "evidence/release-manifest.json", manifest)
    table = []
    for name, r in summary.items():
        cells = [f'<th scope="row">{html.escape(LABELS.get(name,name))}</th>', f'<td>{r["matched"]}</td>']
        for metric in METRICS:
            value = 100*r[metric]["mean"]["rel_err"]
            cells.append(f'<td data-scenario="{html.escape(name)}" data-metric="{metric}" class="{"out" if abs(value)>5 else ""}">{value:+.2f}%</td>')
        value = 100*r["output_tok_per_s"]["rel_err"]
        cells += [f'<td>{value:+.2f}%</td>', '<td>' + ("完整" if r["sample_integrity"]["passed"] else "799/800，1条断流") + "</td>"]
        table.append("<tr>" + "".join(cells) + "</tr>")
    compact = {name: {m: {s: r[m][s] for s in STATS} for m in METRICS} for name, r in summary.items()}
    page = (REPO / "scripts/release/page_template.html").read_text()
    replacements = {"__TTFT__": f'{errors["ttft"]:.2f}', "__TPOT__": f'{errors["tpot"]:.2f}',
                    "__E2E__": f'{errors["e2e"]:.2f}', "__TPS__": f'{errors["throughput"]:.2f}',
                    "__TABLE__": "".join(table), "__DATA__": json.dumps(compact, ensure_ascii=False).replace("</", "<\\/")}
    for key, value in replacements.items():
        page = page.replace(key, value)
    (OUT / "index.html").write_text(page)
    print(json.dumps({"out": str(OUT), "headline_errors_percent": errors, "identity_files": len(unique)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
