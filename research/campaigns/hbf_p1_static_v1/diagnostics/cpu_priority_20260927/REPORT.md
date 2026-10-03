# M1/M3 CPU瓶颈与优先调度（2026-09-27）

最新目标：全部M1/M3实验优先，M5/M6可慢跑。已保持48个服务器worker和所有科学状态，仅调整宿主CPU资源：M1/M3共24项使用20个物理核心池，其余M4/M5/M6共24项使用6个物理核心池。优先任务减少时，未用核心自动归还其他任务。没有重启正式case、缩trace、改QPS或修改模型/存储参数。

## 现机与争用实测

实际Xeon Gold5320：26物理核/52逻辑线程、单socket/NUMA0。本次忙碌频率约2.8GHz；CPU/内存/IO PSI当时接近零，48个独立单线程进程都在计算。52逻辑线程不等于52独占物理核心。perf对应内核工具不可用且ptrace受限，未修改系统权限；采用独立短段cProfile和同一物理核SMT对照，未附加调试器热改正式进程。

固定探针使用原commit99a65e23、原TP2DP4、原A1/A2/A3，batch8、每请求prefill128、1个prefill+8个decode核心步。它不是完整trace，也不包括完整服务调度和日志导出。SMT实验暂将正式worker避开两个物理核，分别测试探针单独使用物理核、另一SMT线程执行CPU整数负载；3轮交替顺序，随后48个正式worker原亲和已恢复。各轮相同模型模拟延迟/资源/计数科学SHA完全一致。

| 探针 | 单独占用物理核中位秒 | 共享SMT中位秒 | 独占核相对速度 |
|---|---:|---:|---:|
| M1/A2 | 2.582 | 4.309 | 1.67× |
| M3/A3 | 0.536 | 0.935 | 1.74× |

这是受控短探针的SMT干扰，不是正式case提速承诺，也不是20/6调度策略的直接整trace实测。新策略的长期收益需要后续运行观察。

## 代码热点

6个核心步诊断中，memory process_step累计时间占外层被测调用窗口约86–96%；GPU算子估算约3–12%。采用外层计时作分母，不将cProfile重入累计时间或重叠函数百分比相加。cProfile有开销，这些比例不是完整trace的精确分解。

| M1/M3 | A1调用次数 | A2调用次数 | A3调用次数 |
|---|---:|---:|---:|
| M1 | 2,081,957 | 5,057,051 | 2,054,177 |
| M3 | 1,430,750 | 3,434,020 | 1,446,519 |

M1/A2的9个核心步包含92,191次resource记账调用、27,642次transfer_many、76,966次LRU insert。`_record_reservations`是内存里的资源/字节计数，不是磁盘写日志；当前主要问题不能说成日志I/O等待。已有算子shape cache、路由共享、lazy/periodic fabric不能消除层×token bin×TP rank×expert/KV tile的Python循环。

`HybridMoeMemorySystem._touch_attention_kv`每decode步遍历先前KV tiles；上下文增长会增加访问项。单请求的CPU循环量包含大致O(global_attention_layers × output_tokens × (prompt+output)/tile_tokens)这一项；这是从代码结构得到的量级描述，不是整个模拟器统一复杂度或已证明二次瓶颈。每个rank、layer、wave的tuple/dict/对象创建和LRU访问又带来较大常数。

## 后续最有价值的实现优化

1. 将静态层/权重/专家布局预编译为可复用结构，减少每步重复拆波与构造tuple/dict。
2. 对满足条件的连续驻留KV/权重访问做批量记账，保留LRU顺序、容量、脏写回、链路竞争和虚拟完成时间；不能为了快直接跳过状态更新。
3. 将热点循环和计数器批量更新移至紧凑数组或编译实现，先逐步数值/计数/容量等价检查，再考虑正式版本迁移。

本轮只完成热点诊断和不丢进度的CPU优先调度，**尚未把上述新的核心优化部署到正式case**。没有把不同硬件参数的phase2 service table套回正式原方案。当前进程仍使用冻结99a/4db科学代码。

## 新服务器判断

52物理核心的机器可增加独占核容量；若52指逻辑线程，则不应按52物理核计算。2.6GHz本身不足以判断单核速度，现机忙碌已约2.8GHz，还需CPU代际/缓存/内存子系统。192GB可用于本项目，但不能按每case固定3GB塞满；M6已出现约11GB单项RSS，需要系统余量与实测峰值+25%准入。新机适合承接慢任务并释放现机M1/M3资源，具体分配需确认型号。运行中case不能仅复制progress.json就续跑，当前没有通用跨机checkpoint。

来源：[Intel5320规格](https://www.intel.com/content/www/us/en/products/sku/215285/intel-xeon-gold-5320-processor-39m-cache-2-20-ghz/specifications.html)、[Python线程/GIL说明](https://docs.python.org/3.13/library/threading.html)。测量证据evidence.json，探针probe.py；完整诊断原始文件位于server同名diagnostics目录。
