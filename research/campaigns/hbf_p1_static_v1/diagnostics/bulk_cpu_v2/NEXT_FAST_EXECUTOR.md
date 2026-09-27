# 下一步：编译整个有限存储执行过程，而非只编译零散函数

目标：在保持原模型、完整trace、4QPS、TP/DP和硬件配置的情况下，显著减少宿主CPU时间。它是软件实现优化，不是新的HBF placement机制。以下尚未实现，不得作为已部署能力宣传。

## 优先保留的科学语义
- 请求到达、dynamic batch、prefill/decode、模型算子工作量。
- 每rank独立的有限缓存容量、严格LRU次序、dirty writeback、KV/state初始化/释放。
- 原静态plane-striped映射、finite staging、HBF/SSD/近端带宽和时延、读写方向与时序。
- request/case/operator/memory-link及dynamic-batch窗口结果；GC/lifetime仍not_modeled。
- prefix-off，完整输出，不删除长请求，不改QPS，不采用FlashAccel/HBFlex。

## 必须减少的宿主工作
1. 对象名称在注册时分配整数ID，热路径使用连续数组；字符串、tuple、dict只在配置/输入/输出边界出现。
2. 缓存使用整数键的容量表和双向LRU索引；cache访问、victim选择、dirty写回在一个编译循环中执行，不逐tile回调Python。
3. 模型静态层计划、组件尺寸、专家布局预编译；运行时只提供请求位置、token数量、原路由结果与GPU阶段预算。
4. service effect编译为数值数组。命中直接推进时钟并累加数值计数；首次遇到的传输形状使用原exact fabric求解后注册。不能把冷形状默认为0或借用错误带宽。
5. 原Python调度器每step调用一次或少量几次编译执行器；结果只在step/window边界转成原事件schema。
6. 首先覆盖M1/M3 A2/A3；SSD按相同抽象接入但保持原PCIe/controller方向语义。对不支持的条件整体回退原执行器，避免部分状态丢失。

## 验收与迁移门槛
- 首先用当前参考实现与候选比较长上下文、小/大batch、resident和miss、容量边界、脏写回、请求释放和跨窗口；整数账本一致，浮点遵循既有严格容差。
- 比较完整请求回放、原始窗口记录和最终请求结果，不仅比较某个内核耗时。
- 在实际服务器上配对测CPU/墙钟/RSS，目标至少数倍；不以单次微基准推全trace。
- 将重跑成本计入实际交付收益。若仍只是10%–30%的收益，不重启当前正式case。
- 只有明确输入和证据足以支持时才生成新版本、manifest及迁移方案；旧结果不拼接、不覆盖。

## 同时可用的交付策略
按原DP归属做宿主并行在小例中已验证等价，但正式输入守恒、归并和结果检查还需接入。它用于优先首组完整结果，并不会自动减少整个矩阵的总CPU开销。当前没有部署。

## 不直接照搬HBFstudy的部分
其汇总算子成本/状态对象管理可以借鉴，但直接替换为固定带宽或旧经验系数，会失去当前有限SRAM/专家干扰问题的解释能力。若另行采用有误差的系统service surrogate，必须单独标明假设、覆盖域和held-out误差，不把它称为与详细参考严格等价。
