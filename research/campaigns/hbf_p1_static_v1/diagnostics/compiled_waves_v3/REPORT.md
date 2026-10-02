# 保留细粒度的整段访存编译执行器：候选v3（2026-09-28）

## 当前结论
用户明确：细粒度访存对新模型必要，不能删除。当前优化只改变宿主执行方法，保留原模型、完整输入输出、QPS、TP/DP、缓存容量、LRU、脏写回、KV/state、专家路由、页面/有限staging/链路和时序。没有启用related-work机制或粗GC。当前正式60项及冻结worker未重启，候选没有部署到服务器。

新增默认关闭的TOKENSIM_COMPILED_WAVES：Python继续处理原调度，C++整段处理权重/专家和KV波次；首次形状调用原exact fabric，后续复用其数值执行计划。实际cache hit/miss、淘汰、dirty顺序每次仍更新；共享的只是只读服务计划，不是rank缓存或状态。可加统计留在编译上下文中，在步骤/观察边界输出；时钟和SSD方向状态即时更新。编译不开fast-math或FMA。

## 已实现与验证
- _wave_executor.cpp：有序cache phases、稀疏数值service plans、连续波次执行、按step合并统计。
- compiled_waves.py：按冻结profile共享只读plan；每rank仍有独立缓存、fabric、计数和时钟。
- KV批处理支持resident与miss，但严格保留原逐victim串行写回。
- 未满足idle/static_queue0/无callback等条件时回退原路径，并先提交未输出的编译计数。
- build_wave_executor.py使用临时文件原子替换；运行器要求case绑定C++源及二进制hash，不能继承shell环境偷偷开启。
- 编译执行器14项测试通过；原service-packet14项回归通过；4项运行绑定测试通过（包含重复基础测试，不将它们相加当唯一测试数）。

## 一个实际发现并修正的候选缺陷
最初KV批处理把同一cache中多个脏victim作为并发组传输，而原_fetch/_writeback按victim串行。这在对齐/等长的小probe中未暴露，32个完整官方请求出现了约毫秒级时序差异。候选当时被拒，未进入正式运行。
现在serial_writebacks单独绑定执行计划并逐victim推进；专门加入多个小dirty对象被一个大KV块淘汰的测试，A1/A2/A3均通过。旧候选和旧验证输出保留，不冒充修正后的通过结果。此修正也覆盖尚未部署的v2 KV批处理路径。

## 32个完整官方traceB请求的最终对照
相同请求ID、输入、全部输出、时间戳、4QPS、模型/硬件/精度，使用生产compact writer。本机CPU0，存在原本机后台任务。仅诊断窗口，不是正式完整trace，也不能据此承诺全case倍率。

| 模型/架构 | 原CPU秒 | 新CPU秒 | CPU倍率 | 原墙钟秒 | 新墙钟秒 | 墙钟倍率 |
|---|---:|---:|---:|---:|---:|---:|
| M1/A2 | 202.379 | 131.763 | 1.536 | 251.521 | 159.593 | 1.576 |
| M3/A3 | 59.174 | 49.294 | 1.200 | 75.514 | 67.965 | 1.111 |

两组各32请求、27052输入token、3705输出token，均全部完成。请求结果、每rank账本、LRU及各类窗口记录已比较。
整数保持一致；请求与其他科学浮点字段沿用rel1e-9/abs1e-12。M1有12项累计service_busy_s的加法舍入差异，最大4.26324e-11秒（0.0426324ns）；仅对这些可加忙碌时间观察量采用0.1ns绝对数值容差，其余条件不放宽，所有原始差异保留在e2e/roundoff_details.json。M3没有超出原比较容差的窗口差异。这是浮点累加规则，不是允许删细节或放宽毫秒级建模错误。
最终收据：e2e/results_verified.json。旧结果e2e/results.json、results_serial_fixed.json分别保留原语义失败和更严busy观察容差的结果。

## 其他性能证据的边界
step_rows/paired_results.json是长上下文核心步探针，约1.19–1.71x CPU；它早于serial-writeback修复，属于当时在这些输入上通过的局部证据，不能覆盖最终端到端对照或推广全trace。kv_shared/和根目录paired_results.json是更早候选，均不是正式实验结果。

## 下一步与当前部署状态
当前收益是真实测得的，但尚未做到全路径数倍加速。剩余Python缓存对象/递归状态更新等可进一步移入同一数值执行器；原DP副本也可用于宿主并行，但必须保留原ID/时钟与总资源核算。不得再提以删除关键细节换速度的方案。
服务器ABI构建、代表性服务器吞吐以及实际重跑收益尚未验证。当前不生成新正式manifest、不为这批局部结果重启已有case。正式队列继续原程序自主运行。
