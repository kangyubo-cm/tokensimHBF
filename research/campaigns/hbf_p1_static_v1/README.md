当前M1/M3 CPU优化已实现并验证：22项使用76ad原生C版本从完整trace起点重跑，旧partial保留为历史；M1/M3的A2-thinking两项继续旧版，避免重跑损失。实际数据比较与编译/部署证据见diagnostics/cpu_optimization_v1/REPORT.md。有效60不变，页面排除历史版本，CPU实现加速不等于新的真实HBF精度验证。

当前优先级：全部M1/M3首要，24项使用20物理核心CPU池，其余24个server任务使用6物理核心池；仍保留48进程，本机分工不变。优先任务结束后自动释放核心给其他任务。宿主CPU亲和变化不修改被模拟GPU硬件或科学配置。诊断与短段测量见diagnostics/cpu_priority_20260927/REPORT.md。

# 当前：服务器48并发＋本机最多4核，总范围60

最新用户授权服务器再加4线程，运行M5的SSD四trace；原44个任务保留。SSD组M6四项仍在服务器等待。本机仅承接原HBF组M5/M6 A2/A3 coder/thinking8，最大4核且按内存接续。科学配置/完整trace/代码版本不变，结果继续自动收集和复核。

--- 以下为历史调整与详细口径，资源上限以上述为准 ---

# 当前执行：服务器44项＋本机最多4项，总范围60

新增SSD中的M1/M3/M4四trace共12已优先启动，服务器原32全部保留，共44并发。**本机只承接原HBF组M5/M6×A2/A3×coder/thinking8项**；新增SSD中M5/M6的8项仍在server排队。有效范围始终60，不恢复M2。

本机执行目录`/home/kyb/HBFidea/session2/results/local_hbf8_v1`，最多4单线程worker，CPU仅0,2,4,6。先运行4项M5，M6按内存自动接续：本机WSL约23GiB，RAM预算16GiB，M6单项按12GiB预留，不能保证M6四项同时跑。电脑需要保持开机、不休眠、WSL运行。

本机与server原HBF使用完全相同的commit99a65e23、case文件和完整plan；运行位置由主队列独占分配避免重复。科学代码不改；本机环境单独记录，host wall时间不用于跨host比较。进度每60秒回传，完成结果自动压缩、校验并上传server external_results，再由主队列独立复核纳入60项结果。可用本目录既有查看进度入口查看两端，无需GPT唤醒。

--- 下方为此前范围与统计口径，资源与主机分工以上述为准 ---

# 当前有效实验：60项，新增SSD20对照

2026-09-27最新授权：M1/M3/M4/M5/M6 × A1/A2/A3 × 四完整官方trace = 60。原HBF40优先，新增GPU-HBM-SSD20排在其后等待空位，最多32单线程worker，失败保留并继续其他case；M2仍取消。模型TP/DP/精度、B200八卡、节点4QPS、prefix-off、完整请求和common fabric保持原批准方案。

A1每GPU保留180GiB HBM，4块3.2TBSSD经共享PCIe5x16，合计12.8TB标称容量；56/27GB/s为四盘顺序上限，并受PCIe/IOPS/小IO服务时间限制。无hostDRAM免费缓存。SSD内在延迟与小IO曲线属于D级研究假设，未实测校准；SSD内部NAND/GC/WAF/寿命不建模，页计数是SSD接口IO记账。A3原研究配置192GiB HBM，与A1原生180GiB不同；架构比较不是纯链路单因素消融。

新增case固定commit4db0102，原40继续99a65e23，模拟核心文件相同；新版本只允许A1入口并明确SSD计数口径、按case选择冻结release。原manifest48和取消记录保留，独立SSD20 manifest通过queue_override追加，结果目录results/ssd20。完成后自动输出与A2/A3同格式的request、dynamic-batch、operator、memory-link、counter和postcheck记录。

--- 以下保留历史范围及详细口径，范围以本段为准 ---

# 当前有效实验：40项，M2已取消

2026-09-27最新用户指令覆盖下方旧计划：保留M1/M3/M4的24项，取消M2的8项，立即让M5/M6补位；共5模型×2架构×4trace=40。当前并发上限32，M5/M6先各4项（A2/A3×traceA/traceB），后各4项（coder/thinking）随空位自动加入。
原manifest48及M2部分输出保留作历史；queue_override.json定义有效40项，原formal32/followup16目录名保持。M2状态cancelled_by_user，不能算正式成功。原24个worker和科学代码99a65e23不变，仅控制器57108bfe实现取消及提前补位。

--- 以下为原计划及统计口径，范围以本段为准 ---

# 原批准 P1：静态 HBF，32 + 16 项

本轮复用原模型和硬件，正式范围为 **M1–M4 × A2/A3 × traceA/traceB/coder/thinking = 32**，完成且结果检查全部通过后自动追加M5/M6的16。八卡B200，节点总4QPS，prefix-off，完整请求和输出；不执行旧128/512，也不执行K3/Qwen3.8候选矩阵。

| 模型 | TP × DP | 精度 |
| --- | --- | --- |
| M1 Qwen3.5-35B-A3B-FP8 | 2 × 4 | 原批准混合FP8 |
| M2 Qwen3.5-397B-A17B-FP8 | 8 × 1 | 原批准混合FP8 |
| M3 Kimi-Linear-48B-A3B-Instruct | 2 × 4 | 原批准BF16 |
| M4 NVlabs GDN2-1.3B pure | 1 × 8 | 原批准精度，零global KV |
| 后续M5 DeepSeek-V4-Flash | 4 × 2 | 原批准混合FP4 |
| 后续M6 DeepSeek-V4.1-Flash | 8 × 1 | 原批准混合FP4 |

## 自动执行

服务器根 `/home/kyb/HBFidea/campaigns/hbf_p1_static_v1`。唯一服务 `hbf-static-p1.service`，运行程序 `research.hbf_campaign.static_p1.queue`。8个traceA前128完整请求烟测通过后自动放行正式32；正式32全部通过自动结果复核后进入后续16。失败不覆盖、不自动重跑，其他当前批次继续；真实失败会保留原因并阻止不安全的跨批扩展。程序独立运行，无需GPT定时唤醒。

正式最多32个单进程单线程worker，数学库线程全部1。初始每worker按3GiB占位、后续以RSS×1.25与3GiB较大值占位，RAM预算192GiB、主机可用48GiB、磁盘余量20GiB为新增准入底线。触底只暂停新任务。单case超过3GiB不自动杀死；3GiB是准入估计而非实际内存承诺。

`progress.json`是简明进度；`queue_state.json`列出PID、输出目录和失败原因；`manifest.json`绑定48项配置和代码提交；`smoke_gate.json`、`formal32_gate.json`记录门禁。每个输出目录独立，历史失败在`history/`。不会启动旧服务。

## 本轮时序与统计边界

复用原A2/A3参数和GPU analytical operator组合，有限SRAM/HBM近端缓存、state/KV与expert账本不变。HBF使用原synthetic round-robin静态条带代理；无FlashAccel/HBFlex runtime balance、hot-plane offload或lifetime packing。HBF批量服务使用原精确page-wave向量计算、空闲模板、周期复用和有界memo；完整生产trace不会调用`hbf_micro`逐page模拟，也不使用其失败的mixed-locality插值区域。显式queue0参考把方向切换隔离，在当前依赖模型内核算media/link/入口竞争。它不代表真实后台队列已校准。

第二阶段table的media/link参数与原批准配置不同，因此没有直接套用其延迟或误差数字。本轮结果仍是原参数下的分析预测，不能宣称拥有第二阶段0.947%的微模拟误差，更不能称真实HBF误差。

GC latency/reclamation为`not_modeled/accounting_only`。逻辑state/KV写、实际产生的HBF link写及physical page写有数值；physical_page_write_bytes / h2f_write_bytes（分母非零时）仅是页粒度写入放大，**不是GC WAF**。请求释放的逻辑对象失效和near-cache removal被计数；物理FTL invalidations、真实GC WAF与寿命是null。

## 输出

- `requests.jsonl`：每请求输入/输出、到达、首token、完成、TTFT/TPOT/E2E。
- `dynamic_batch_windows.jsonl`：每副本10模拟秒窗口的步数、batch、排队峰值、prefill/decode/output tokens。
- `operator_windows.jsonl`：原operator composition按kind/phase/rank的工作量及耗时统计。
- `memory_link_windows.jsonl`：按resource/tensor/phase/rank的逻辑/物理字节、busy、queue、stall和容量峰值。
- `counter_windows.jsonl`：各rank累计state/KV/expert/HBF计数，差分可得到窗口增量。
- `summary.json`：每rank模型、容量、residency账本和最终计数。
- `postcheck.json`：独立流式复核后的请求/token守恒、延迟分位数、吞吐及上述窗口索引。

窗口以step起点归属；跨窗step的统计不是精确逐时刻积分。资源busy/queue跨rank求和不是E2E critical path。未建模字段保持null，不能按0解释。正式结果与128请求烟测分目录，二者不可混用。

## 当前启动记录

已冻结48配置，使用commit `99a65e23de1a340fd4a2ef69ef70764a746d80a6`。初始入口导入顺序问题以及旧Arrow日志辅助线程问题均已修复，失败/停止烟测输出保留。最终8项烟测仍在运行；以服务器实时文件为准，不预先声称正式32已启动或实验完成。
