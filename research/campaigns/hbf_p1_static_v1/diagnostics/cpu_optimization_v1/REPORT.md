# M1/M3 原生CPU优化：实现、验证与部署

科学代码版本：76ad286f42b6fb27a80105d2521a89c75df63c22。优化未改变模型/精度、TP/DP、GPU配置、memory profile、QPS、prefix-off或完整trace。C实现不开fast-math/FMA；原Python参考路径保留。

## 已实现

1. 静态层/权重波次与专家描述符预计算，并在相同rank几何之间共享不可变布局。
2. 权重访问的LRU命中/逐项有序淘汰、脏写回列表、容量和峰值记账移入C批处理；物理传输时序仍按原服务路径执行。
3. 已驻留KV的批量验证/访问；任何缺失在修改状态前回退原路径，prefix alias/复用条件禁用该快路径。
4. 主存服务采用已有缓存effect的连续计数数组，在C中更新相同服务偏移、排队/忙碌时间、读写字节和periodic journal，省去逐次Reservation对象。
5. MoE counter-based top-k直接生成连续int64数组，重试和64位溢出与原NumPy流逐位一致。
6. CacheEntry使用slots；CPU embedding block seed缓存有界且不启用模型prefix-cache；primary effect缓存补齐已有上限，减少无界host对象增长。

代码在TokenSim/hardware/cpu_layouts.py、_cpu_kernels.c及原memory/routing模块小范围接入；未重构TokenSim主框架。build_cpu_kernels.py按实际Python ABI构建，记录二进制/源码SHA与编译命令；case runtime明确绑定artifact。

## 验证与实测

最终新增8项不变量覆盖：专家顺序/字节、LRU与脏写回、KV resident/miss回退、绝对时序与计数、缓存上限、路由逐位一致、embedding seed一致。另有hybrid/route/fabric/SSD/lazy回归。服务器CPython3.10也通过新增8项。

同机同一隔离物理核心比较：M1/M3×A1/A2/A3×3种形状共18对核心步，以及6对官方traceA前4条**完整请求**（保留原输入和完整输出，含生产紧凑writer），48次执行均通过科学输出比较。整数计数/路由相同；浮点相对容差1e-9、绝对1e-12。只忽略CPU模板命中等实现遥测；实际LRU/容量/脏写回/请求和字节计数均比较。诊断请求不计作正式完整trace结果。

核心步样本提速约1.15–1.50倍；以下为完整请求短回放的CPU时间，**不是全trace完工时间保证**：

| 模型/架构 | 原版CPU秒 | 新版CPU秒 | 原/新倍率 | CPU时间减少 |
|---|---:|---:|---:|---:|
| M1 / A1 | 34.967 | 26.775 | 1.306× | 23.4% |
| M1 / A2 | 89.863 | 81.574 | 1.102× | 9.2% |
| M1 / A3 | 34.144 | 26.447 | 1.291× | 22.5% |
| M3 / A1 | 25.919 | 19.646 | 1.319× | 24.2% |
| M3 / A2 | 68.162 | 60.626 | 1.124× | 11.1% |
| M3 / A3 | 25.528 | 19.990 | 1.277× | 21.7% |

## 正式执行的处理

已准备22项不可变native替代case，并保留旧部分输出为superseded_for_cpu_upgrade。新版本从完整trace起点重跑，不拼接旧数据、不缩短输入输出。M1/A2/thinking和M3/A2/thinking两项继续原进程：其已完成请求比例约7.3%/9.2%，A2实测短回放增益约10–12%，保守筛选认为重跑收益不足。筛选仅作调度启发式，不把token/request完成比例冒充精确剩余CPU工时。

旧case与manifest保持，新manifest位于server additions/cpu_native_76ad286；queue_override.exclude_case_ids将旧版本从有效60项中移出，旧结果仍可追溯。08:55UTC实查21项native运行并映射正确.so，另1项因初始内存预留等待；其余26个server worker及local4保持。服务器不突破192GiB预算；运行900秒且有新鲜进度后自动按VmHWM×1.25更新预留，为等待项自动补位。本机16GiB政策不变。09:05UTC成熟内存计量已自动放行最后1项：22native全部运行，server48/local4，8个M6等待，无资源告警/错误；正式完整case仍0。

## EPYC7K62建议

为当前M1/M3优先结果，**不必把新增服务器作为前提，也不建议仅为2.6GHz立刻新增付费资源**。24项已经并行，本次主要解决软件热点；7K62可增加总吞吐，但未经本项目短探针对照不能承诺单项更快。若它已是可用闲置资源，可用于慢任务或待跑任务；192GB按实测RSS及余量安排，不能按每项固定3GB塞满。PassMark所记录的7K62为48核96线程、2.6GHz，而用户所说52核需以实际实例CPU配额/拓扑为准。

来源：[PassMark原始型号与测试记录](https://www.cpubenchmark.net/cpu.php?id=4859)。本报告未连接或部署新服务器，也未把其通用跑分换算为本模拟器加速倍率。

证据：final_server_evidence.json（配对结果与构建信息）、rollout_verification.json、paired_bench.py/final_bench.py/e2e_probe.py。完整science快照/pstats/log保留在server diagnostics/cpu_optimization_v1，正式产物仍在各自冻结case输出目录。
