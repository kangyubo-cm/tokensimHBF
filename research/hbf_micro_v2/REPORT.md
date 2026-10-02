# 第二阶段实现与验证报告

**结论：快速参考实现、微验证和CPU性能诊断已交付；正式32格保持未放行、未执行。**

本轮完成三类参考policy、详细微扫描和快速表、Kimi/Qwen语义原语、tokensimHBF接入、留出误差分析、完整case剖析、六档worker测试，以及32格候选绑定。这里的“完成”指这些软件与验证交付，不是宣称HBF实体或完整GPU执行已精确校准。

## 可交付内容

| 项目 | 入口与当前边界 |
| --- | --- |
| 三个参考policy | `hbf_micro/policies.py`；naive、flashaccel_like、hbflex_like；完整复现论文的声明不成立，具体子集见IMPLEMENTATION |
| detailed micro / replay | `media.py`、`simulator.py`、`replay.py`；物理R/P/E、有限缓冲、GC/WAF/wear和原始事件 |
| 快速service table | `service.py`＋`tables/service_table.json`；32,400微场景＋45次program-wave断点测量；全trace不逐page调用micro |
| native模型原语 | `models.py`、`primitives.py`、`primitives/index.json`；16组source-bound示例，chunkwise prefill与同边界handoff |
| 系统接入 | TokenSim新增`hbf_service`后端与profile参数；保留原调度/容量/通信框架，GPU部分为分析式参考 |
| 留出与失败区域 | `tables/heldout_final.json`、`evidence/locality_failure_diagnosis.json` |
| 性能和并发 | `evidence/performance_optimized/`；完整traceA和六档双轮单OS线程测试 |
| 正式候选 | `manifest32.json`、`execution_plan.json`；全部full trace，0正式执行，4项预期权重容量不可行 |

## Service-model误差

下列误差相对我们的detailed micro-sim；不是相对真实HBF。最后一版使用新的留出种子20260929。前两版失败/诊断结果保存在tables的独立历史目录，未择优混进当前统计。

| 留出集 | 数量 | 平均绝对相对误差 | P90 | 最大 | 超过10% |
| --- | ---: | ---: | ---: | ---: | ---: |
| 一般新形状/混合队列 | 240 | 3.36% | 8.74% | 81.04% | 24 |
| 无后台队列的大传输 | 54 | 0.95% | 4.31% | 4.88% | 0 |

最大81.04%不能忽略。其代表case为flashaccel_like、read129页、512planes、skew1.2、write fraction0.8、queue4：detailed87.804us，fast158.956us。一次控制诊断确认，skew的归整同时改变了后台hot-page集合和重复写依赖，带来71.152us差异，接近一个75us program。这是特征表示不足，不能简单靠带宽乘数修正。HBFSim将locality_bucket独立建类，正好提供了参考。

当前生产长度诊断采用明确的串行layer、queue=0参考，不能据其成功宣称异步混合队列已通过。高于已验证尺寸的大读传输仍使用组合假设，不能宣称无限尺寸误差有界。

## 完整case的CPU剖析

配置：Qwen3.8-Flash-Next、B200计算模型×8/TP8、HBF-direct、完整官方traceA的4QPS时间缩放计划。下面是模拟器在CPU上的运行成本，不是GPU实测。

| 指标 | 优化前 | 块对象复用后 |
| --- | ---: | ---: |
| 请求数 | 43,058 | 43,058 |
| 输入token | 100,382,715 | 100,382,715 |
| 输出token数量 | 18,535,289 | 18,535,289 |
| 调度步 | 77,371 | 77,371 |
| 模拟循环wall | 221.247s | 214.611s |
| 总wall（含初始化/检查） | 236.097s | 229.572s |
| CPU时间 | 236.081s | 229.558s |
| 峰值RSS | 4.283GiB | 1.719GiB |
| 保留step日志行 | 0 | 0 |

请求数量、输入/输出token数量、总调度步数、预测最终时刻完全一致。此次对象复用使wall约下降3.0%、RSS下降59.9%；不能把它说成数倍提速。完整case约3.6分钟说明新的聚合后端可以处理完整长度，不能据一个case承诺全部32的工期。HBM-only低batch场景可能有更多调度步。

剖析只对其中512步开启cProfile，避免把全程instrumentation开销当正常运行成本；完整请求集仍全部执行完成。主要CPU热点包括SimPy/调度、request/block管理、fast backend与通信估算。读表LRU记录480,314 hits/1,024 misses；weight-shape缓存67,148 hits/10,223 misses。有界缓存、共享表和无逐page主循环已经生效。

本配置预测虚拟系统耗时为255076.774s（约70.85h），与约215s的host wall完全不同。其中粗GC参考占约93%，受victim=.25与copy资源假设支配；这个虚拟值不是可信的真实HBF性能结论。正式研究前应优先复核GC资源和生命周期，而不是把该数值解释成HBF必然很慢。

## Worker scaling

真实TokenSim调度器＋相同fast backend；每个worker单进程、单OS线程，验证全部worker线程数为1。固定2048-request诊断工作负载持续30秒，双轮顺/逆序；首轮初始化barrier排除，后续case重建开销计入。指标是全机调度步/s与scheduled token/s，不是GPU输出吞吐。

| Workers | 调度步/s中位数 | 两轮范围 | scheduled token/s | 测试合计峰值RSS |
| ---: | ---: | ---: | ---: | ---: |
| 13 | 8,057.2 | 8,046.0–8,068.4 | 4,985,314 | 5.23GiB |
| 20 | 11,089.1 | 11,018.6–11,159.5 | 6,514,901 | 8.05GiB |
| 26 | 12,635.6 | 12,616.7–12,654.5 | 7,786,399 | 10.46GiB |
| 32 | 12,871.7 | 12,863.9–12,879.5 | 7,779,171 | 12.88GiB |
| 40 | 12,852.7 | 12,826.2–12,879.1 | 7,668,318 | 16.09GiB |
| 52 | 12,415.3 | 12,412.0–12,418.7 | 7,656,410 | 20.92GiB |

程序按预先声明的调度步/s中位数选择 **32 workers**。32与40的差距很小，区间重叠，26–40接近平台区；不能声称32是所有模型的唯一最优。52没有带来更高总吞吐。正式资源计划仍保持192GiB预算、host可用48GiB和home磁盘20GiB底线；不能把2048请求测试的RSS直接外推到完整case。

第一轮固定分片测试存在辅助TMonitor线程和末尾排空偏差，已单列为历史诊断；没有用其26-worker建议替代本轮结果。

## 正式32格与主会话放行结论

2模型×4存储×4完整trace，共32。统一B200×8、TP8、节点4QPS、prefix-off；相同多卡互连。Qwen BF16；Kimi routed MXFP4及其他主要BF16模块。Kimi当前存储账本约196.02GB/rank，超过HBM-only的180GiB减reserve，因此该模型的四条trace均有预期容量失败；这不是性能成功，其他配置也不能由此自动推定kernel工作区可行。

**不放行正式32。** 需要先明确解决或限定混合locality失败域，并对长期GC、有限缓冲/工作区和GPU分析式成本的适用范围做研究决策。所有未建模能力在profile、后端描述和输出中标出；不支持的MoE细分指标输出null。当前明确没有正式32执行，也没有恢复旧128/512或GPT定时监管。

测试：46项micro/接口测试＋5项新TokenSim接入/容量/复用测试＋10项既有hybrid模型测试，共61项通过；另完成标准CLI四请求导出检查，确认fast统计保留且未知值为null。不是重新执行全仓库测试，也不是新硬件精度认证。

## HBFSim参考

用户新提供的HBFSim论文与固定版本源码已核对。[详细参考评估](docs/HBFSim参考评估.md)给出可复用的MQSim媒体层、fast/detailed校准、issue/consume区分、字节/几何边界及热—可靠性闭环。该论文没有把注入误差当成真实HBF测量；我们也不继承其0.152%数值。

完整源码和原始证据均在WSL项目；Windows目录是审阅副本。当前代码与性能冻结快照分别保存，标准导出补丁不改变剖析中的模拟时序路径。

实现与配置提交：`bacbf0c53302dd5623e690d48d727c8d2147ccd5`。manifest另保存该code commit、各profile/cluster/model/trace/table身份；这是一份未放行候选绑定，不是正式approval。
