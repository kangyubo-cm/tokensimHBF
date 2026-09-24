# 按研究问题选择模拟器

[发布入口](README.md) · [项目改进](design-review.md) · [实测范围](validation.md)

比较日期：2026-09-24。比较的是建模范围和使用适配，不是把不同论文的误差、运行时间排成一张跑分榜。每个工具都需要匹配目标配置与数据；框架越大、标注“cycle-level”，也不自动意味着任意研究问题都更准确。

## 先选要改变的机制

| 你的主要问题 | 优先考虑 | 选择理由 | 需要补的证据 |
| --- | --- | --- | --- |
| 保持上游基线、常规服务策略/并行探索 | **TokenSim** | 直接使用上游工作流与基线，减少自定义分支差异 | 目标硬件、模型和负载仍需对齐 |
| 新模型结构、KV/state、HBF和多级存储 | **tokensimHBF** | 模型/state表达、硬件派生、HBF语义与细粒度归因 | 特殊模型/新设备的kernel和端到端验证 |
| 复杂异构、P/D或A/F分离、系统通信竞争 | **LLMServingSim 2.0** | 算子DAG、ASTRA-Sim/Chakra、异构设备和内存路径 | 特殊层结构与HBF媒体机制需扩展 |
| 快速部署容量、并行/调度配置扫描 | **Vidur** | 以少量profiling支持服务系统与容量规划研究 | 核对已覆盖模型、上下文、GPU和预测域 |
| GPU指令执行、warp调度、cache等微架构 | **Accel-Sim** | 真实GPU验证、微基准与详细GPU性能模型 | 与服务层的请求/批次与系统路径衔接 |
| CPU/SoC、缓存和操作系统级行为 | **gem5** | 全系统和处理器微架构研究生态 | 构建与目标平台相符的配置/软件基线 |
| DRAM时序、控制器、bank或RowHammer机制 | **Ramulator 2.0** | 专门的DRAM周期级模型 | 和上层访存trace/系统反馈连接 |
| NAND/FTL、SSD队列和控制器行为 | **MQSim** | 多队列SSD与介质/控制器研究 | HBF接入和请求语义不能直接等同于SSD |

后四者不是开箱即用的LLM请求服务模拟器。若论文同时改变上下层机制，应明确两个模型如何交换工作量、时间和反馈，避免把计算与传输时间重复相加。

## TokenSim、tokensimHBF和LLMServingSim怎么取舍

| 维度 | TokenSim main（本工程基线） | tokensimHBF | LLMServingSim 2.0（已核对版本） |
| --- | --- | --- | --- |
| 服务请求、连续批处理、分页KV | 已有基础 | 继承并增加本地scheduled模式与更细导出 | 自有vLLM式调度与内存实现 |
| Dense/MoE、TP/PP/DP/EP | 已有，不能算成我们的独创 | 继承并扩展模型表达 | 有组合并行、专家路由和卸载 |
| MLA、逐层混合、线性递推state | 所比较版本表达范围较窄 | 增加结构/字节记账，部分性能为分析式 | 文档要求特殊结构修改trace/memory代码 |
| HBF/SSD保存与恢复、读写非对称 | main有通用Mooncake/SSD基础 | HBF语义、参数和对照配置 | 当前CPU/CXL路径不能直接当HBF实现 |
| 复杂异构与通信竞争 | 主要是较简化的成本/拓扑估计 | 仍有动态争用近似 | 是其系统层优势 |
| 新硬件没有现成profile | 算子表和分析式路线 | 派生/分层/接入配置与来源标记 | 需要对应profile或模型扩展 |
| 当前验证能否自动移植 | 不能 | 不能 | 不能 |

**用原TokenSim的时机**：问题已经落在其支持范围内，重视上游兼容、复现原基线或希望减少维护自定义扩展的负担。先核对具体提交，不把2025论文和2026代码视为同一个实验版本。

**用tokensimHBF的时机**：你要改变模型结构、区分增长KV与固定state、研究存储放置/接入/HBF读写，或需要追踪请求—步骤—算子—字节之间的原因链。它的优势是这些机制可表达、可检查；不是所有新组合都有已验证的绝对精度。

**用LLMServingSim的时机**：研究重心是多实例异构资源、算子级卸载、A/F与P/D分离、跨设备依赖和互连竞争。它可以成为更合适的系统层基座，但迁移特殊模型与HBF模块仍是实质工作，不能通过换几个带宽参数完成。

## 不建议直接整体替换的原因

LLMServingSim当前代码把算子profile转成带计算/内存/通信信息的执行图，时延主要由profile插值与系统级执行决定。它没有因为使用ASTRA-Sim，就自动成为GPU内部warp/cache或NAND控制器模拟器。

其模型扩展文档明确要求MLA、滑窗等修改内存或trace逻辑；block pool还将Mamba等布局列在当前范围之外。其驱逐/下层写入假设也不同于我们需要显式研究的HBF保存/回写路径。我们的相关扩展同样存在分析式近似，不能只凭功能列表判定谁在所有场景更准。

它的官方验证页仍列有一组MoE的TTFT均值误差−13.6%，而4090配置通过对齐真实KV块数取得很小误差。这恰好说明：应看具体模型与运行条件的验证记录，不直接继承论文的平均误差。

本次推荐是：先用tokensimHBF推进当前模型/内存问题；将LLMServingSim的profiling、bench与系统层设计作为独立对照或后续移植目标。若研究问题转向复杂系统竞争，再基于明确需求选择底座，不因已投入开发就固守任何一个框架。

## 选型前回答四个问题

1. 要改的是服务策略、模型结构、存储路径，还是芯片内部机制？
2. 你关心均值吞吐、尾部延迟、流量、能耗，还是微架构计数器？
3. 目标运行栈是否有合适的profile？没有时，哪些部分只能推演？
4. 合理的参数扰动会不会改变方案排名？相对比较不保证自动抵消模型误差。

## 一手资料与版本

- [TokenSim](https://github.com/pku-lemonade/TokenSim)：本工程main基线`a94554a`，HBF来源`0b8d751`。
- [LLMServingSim 2.0](https://github.com/casys-kaist/LLMServingSim)：本次核对`a4053bc1161872420e1e0607cb3409ef659b828e`；[模型扩展](https://github.com/casys-kaist/LLMServingSim/blob/a4053bc1161872420e1e0607cb3409ef659b828e/docs/docs/profiler/adding-model-architecture.md)、[验证](https://github.com/casys-kaist/LLMServingSim/blob/a4053bc1161872420e1e0607cb3409ef659b828e/docs/docs/validation.md)、[执行图](https://github.com/casys-kaist/LLMServingSim/blob/a4053bc1161872420e1e0607cb3409ef659b828e/docs/docs/reference/trace-format.md)。本轮只读核对，没有完整部署复现它。
- [Vidur](https://github.com/microsoft/vidur)：官方README的容量规划、部署配置和模型/profile范围。
- [Accel-Sim](https://accel-sim.github.io/)；[gem5](https://www.gem5.org/)；[Ramulator 2.0](https://github.com/CMU-SAFARI/ramulator2)；[MQSim](https://github.com/CMU-SAFARI/MQSim)。

除已固定版本的比较外，外部项目可能继续变化，实际选择前应核对目标版本。
