"""Fetch lightweight campaign reports and render a local, model-free status page."""
from __future__ import annotations
import argparse
import datetime
import html
import json
import subprocess
from pathlib import Path

LABELS = {
    "b200_prefix_off_v1": "第一波：B200，prefix关闭（原第三波）",
    "h100_prefix_off_v1": "第二波：H100，prefix关闭",
    "h100_prefix_on_v1": "第三波：H100，prefix开启",
    "b200_prefix_on_v1": "第四波：B200，prefix开启",
}
REPORTS = ("four_wave_progress.json", "four_wave_progress.csv", "four_wave_progress.md",
           "case_results.json", "case_results.csv", "prefix_pair_progress.json", "exploration_summary.json", "exploration_case_results.csv")


def fetch(config):
    remote = """from pathlib import Path
import json,datetime,shutil
root=Path(ROOT)
files={}
for name in REPORTS:
 p=root/'reports/autonomous_results'/name
 if p.is_file():files[name]=p.read_text()
q=json.loads((root/'queue/dispatcher_status.json').read_text())
fields=['pid','updated_epoch_s','max_workers','ram_budget_bytes','committed_bytes_total',
        'mem_available_bytes','stale_worker_policy','stale_worker_alerts',
        'batch_registry_error','admission_holds_error']
print(json.dumps({'reports':files,'queue':{k:q.get(k) for k in fields},
'captured_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
'home_free_bytes':shutil.disk_usage(root).free}))
""".replace("ROOT", repr(config["campaign_root"])).replace("REPORTS", repr(REPORTS))
    result = subprocess.run([
        "ssh", "-p", str(int(config.get("port", 13222))), "-i", config["identity_file"],
        "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", config["host"], "python3 -",
    ], input=remote, text=True, capture_output=True, timeout=90)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "无法读取服务器进度")
    return json.loads(result.stdout)


def render(snapshot, archive_status):
    progress_text = snapshot["reports"].get("four_wave_progress.json")
    progress = json.loads(progress_text) if progress_text else {}
    rows = []
    for wave in progress.get("waves", []):
        cells = [LABELS.get(wave["phase"], wave["phase"])]
        cells += [str(wave.get(k, 0)) for k in
                  ("total", "waiting", "running", "validating", "review_passed", "capacity_limited", "failed")]
        rows.append("<tr>" + "".join("<td>" + html.escape(value) + "</td>" for value in cells) + "</tr>")
    if not rows:
        rows = ['<tr><td colspan="8">自主收集器尚未生成四波报告，请稍后刷新。</td></tr>']
    queue = snapshot["queue"]
    issues = []
    for key, label in (("batch_registry_error", "配置清单"), ("admission_holds_error", "准入控制")):
        if queue.get(key):
            issues.append(label + "：" + str(queue[key]))
    if queue.get("stale_worker_alerts"):
        issues.append("部分任务长时间未更新事件进度，请查看详细状态；程序保留这些任务。")
    budget, reserved = queue.get("ram_budget_bytes"), queue.get("committed_bytes_total")
    if budget and reserved and reserved > budget:
        issues.append("内存预留超过新增任务预算：等待已有任务释放资源，现有任务继续运行。")
    if snapshot.get("home_free_bytes", 0) < 20 * 1024**3:
        issues.append("服务器磁盘低于20GiB：暂停新增，等待已完成结果归档。")
    if archive_status.get("state") in {"attention_required", "waiting_for_local_space"}:
        issues.append("归档需要处理：" + str(archive_status.get("error") or archive_status.get("state")))
    alerts = "".join("<li>" + html.escape(value) + "</li>" for value in issues) or "<li>未发现上述资源或控制器告警。</li>"
    links = "".join('<a href="' + name + '">' + title + "</a>" for name, title in (
        ("case_results.csv", "下载结果表 CSV"), ("case_results.json", "完整汇总 JSON"),
        ("prefix_pair_progress.json", "prefix配对状态"), ("server_status.json", "详细运行状态")))
    exploration = json.loads(snapshot["reports"].get("exploration_summary.json", "{}"))
    extra = ""
    if exploration:
        counts = exploration.get("counts", {})
        extra = '<section><h2>先行机制实验（独立于完整trace）</h2><p>总数 ' + str(exploration.get("case_count",0)) + '；已复核 ' + str(counts.get("reviewed",0)) + '；运行 ' + str(counts.get("running",0)) + '。</p><p>固定上下文与并发、有限decode观测；这些结果不代表完整trace的端到端性能。</p><a href="exploration_case_results.csv">机制实验结果 CSV</a></section>'
    body = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>tokensimHBF 自动实验进度</title>
<style>body{font:16px system-ui,sans-serif;max-width:1180px;margin:40px auto;padding:0 20px;color:#162335;background:#f5f7fa}
h1{font-size:28px}table{border-collapse:collapse;width:100%;background:white}td,th{padding:13px;text-align:right;border-bottom:1px solid #dce2e9}td:first-child,th:first-child{text-align:left}
section{margin:24px 0;padding:20px;background:#fff;border-radius:10px}a{display:inline-block;margin:8px 18px 8px 0;color:#174eac}small{color:#536172}</style>
<h1>tokensimHBF 自动实验进度</h1>EXPLORATION
<p>八模型 × 四存储架构 × 四完整trace × 两GPU平台 × prefix开/关，共512格。</p>
<small>读取服务器时间：STAMP。再次双击“查看实验进度”即可刷新，无需GPT。</small>
<section><table><thead><tr><th>波次</th><th>总数</th><th>等待</th><th>运行</th><th>校验中</th><th>复核通过</th><th>容量受限</th><th>失败</th></tr></thead>
<tbody>ROWS</tbody></table>
<p>按B200关闭 → H100关闭 → H100开启 → B200开启逐波自动推进；本波全部结束后自动进入下一波。已启动任务保留，后续未启动任务均使用已验证的提速版本。容量受限与失败不算性能成功。</p></section>
<section><h2>运行提示</h2><ul>ALERTS</ul>
<p>服务器独立运行实验。自动归档需要本电脑保持开机、登录并联网；电脑离线不会直接停止服务器实验，但磁盘不足时会暂停新增任务。</p>
<p>本机归档：\\wsl.localhost\\Ubuntu-22.04\\home\\kyb\\HBFidea\\session2\\results\\autonomous_archive</p></section>
<section><h2>供后续分析的数据</h2>LINKS
<p>自动复核已标明为机器检查；跨版本配对可能仍需分析时核对适用范围。原始大表保存在经校验的归档中。</p></section></html>"""
    return body.replace("EXPLORATION", extra).replace("STAMP", html.escape(snapshot["captured_utc"])).replace("ROWS", "".join(rows)).replace("ALERTS", alerts).replace("LINKS", links)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    snapshot = fetch(config)
    destination = args.output_dir
    destination.mkdir(parents=True, exist_ok=True)
    for name, contents in snapshot["reports"].items():
        if name in REPORTS:
            (destination / name).write_text(contents, encoding="utf-8")
    archive_file = Path(config["destination_root"]) / "ARCHIVE_STATUS.json"
    archive_status = json.loads(archive_file.read_text()) if archive_file.exists() else {"state": "not_started"}
    (destination / "server_status.json").write_text(
        json.dumps({**snapshot, "local_archive": archive_status}, ensure_ascii=False, indent=2), encoding="utf-8")
    path = destination / "index.html"
    path.write_text(render(snapshot, archive_status), encoding="utf-8")
    print(json.dumps({"html": str(path), "captured_utc": snapshot["captured_utc"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

