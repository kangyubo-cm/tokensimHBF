# 实验推进与完整数据保护 — 2026-09-30

正式范围仍为 56 项：M1/M3/M4/M5/M6/M7/M8 × A1/A3 × 四条完整官方 trace。
B200、节点总 4 QPS、prefix-off、输入输出长度、模型与有限存储语义均未修改。

## 实际状态（北京时间约09:02）

24/56 完整完成：M1、M3、M4 各8项，已独立复核并保留完整原始数据。
7个不同逻辑case正在运行；下表百分比是已经产生的输出token占完整trace输出token的比例，不是完成请求比例。

| 主机 | 模型 | 架构 | trace | 输出进度 |
|---|---|---|---|---:|
| node04 | M5 | A1 | traceA | 20.06% |
| 本机WSL | M5 | A1 | thinking | 10.11% |
| 本机WSL | M5 | A3 | thinking | 10.13% |
| node04 | M7 | A3 | traceA | 14.46% |
| node04 | M7 | A3 | thinking | 3.62% |
| node04 | M8 | A3 | traceA | 27.50% |
| node04 | M8 | A3 | thinking | 16.94% |

weipa 先前能够回应SSH，但最新连接拒绝。网络证据只能证明SSH当前不可用，不能区分物理关机、服务关闭和租期回收。
旧M5/M6 worker 已消失、控制器暂停，不能把旧进度文件当成仍在运行。
未完成旧尝试保留在 node04 的 /home/kyb/HBFidea/weipa_shutdown_rescue_20260929。
M6和M7/M8的A1仍需接续；本轮没有启动未经正式吞吐/等价性放行的M6新执行器。

## 无需重启的主机调度加速

对4个活跃M7/M8 A3案例，分别测量120秒原固定核心和120秒共享物理核心池。
计算进程共享CPU 0–25，排除专供M5的22、25；父进程和协调进程不变。
所有32个rank进程的原亲和均保存；对照结束先恢复，再根据结果正式启用可关闭的亲和管理程序。

| case | 原输出token/s | 池化输出token/s | 短窗速度比 |
|---|---:|---:|---:|
| M7/A3/traceA | 31.28 | 38.98 | 1.246 |
| M8/A3/thinking | 8.53 | 8.53 | 1.000 |
| M8/A3/traceA | 55.41 | 91.63 | 1.654 |
| M7/A3/thinking | 25.58 | 36.24 | 1.417 |

四case速度比中位数1.331；完成输出比例推进速度之和1.476。
生产进度更新存在量化/滞后，案例阶段也变化，因此这不是严格同一工作量的整trace性能验证，不能据此承诺整case提速或完工日期。
物理核心忙碌率28.32%→32.39%，说明提高CPU满载率本身不是主要目标。
管理程序仅修改OS CPU亲和，不修改simulator、配置、事件顺序约定或结果文件，也不重启任何科学worker。
M5服务器compute PID129016/129017继续分别使用CPU22/25；本机仍限4核。
后续同一已验证M7/M8 A3执行版本自动获得同样设置，无需GPT逐项调度。

M5 A1 thinking已由本机执行，服务器后续队列去掉重复thinking，仅依次接续traceB/coder。
只替换等待控制器，现有M5父/子worker PID129005/129016/129017未变。

## 完整数据与代码保护

- 归档器新增M5 native/DP2和M7/M8 rank-process两处结果入口，只收集完整成功正式结果，排除smoke/shard。
- rsync保留每个结果目录全部文件；逐文件SHA校验、独立计数/科学配置复核后生成收据。
- 完整request流、rank/shard数据、dynamic-batch/operator/memory-link/counter时间窗、KV/state/expert/weight流量、读写/脏写回/命中/排队/stall等既有字段全部保留。
- 不以E2E/TTFT汇总代替原始流；既有not_modeled/null不改成0，也不新增无界token×layer×page日志。
- 24项完整结果的本机归档和实验室数据盘镜像已有25份校验收据（包含1份历史重复），约12.15GB结果；唯一case数仍为24。
- 新增精确执行代码备份：/mnt/n0n1/kyb/tokensimHBF_final56_20260929/active_code_20260930；M5 2266文件、M7/M8 2261文件，包括dirty源码、完整data与native库。仅排除.git元数据和生成的Python字节码；Git HEAD/status/完整binary diff另存，所有复制文件与源文件SHA一致。
- 新增配置绑定备份：同目录active_bindings_20260930，保存20份case配置和11份直接引用的模型/cluster/storage输入并验证已有SHA；完整官方plan已在inputs镜像。
- 源输出不删除，不把旧未完成结果拼接成正式结果。

亲和控制：/home/kyb/HBFidea/diagnostics/final56_affinity_pool_20260930/policy.json。
关闭enabled或停止该控制进程会恢复仍存活且身份匹配的进程原亲和；不要对整个实验进程组发停止信号。
