# 相对原 TokenSim 的设计评议与改进

[发布入口](README.md) · [使用指南](user-guide.md) · [验证结果](validation.md)

## 比较的究竟是哪一个“原版”

| 对象 | 固定版本 | 本文的使用方式 |
| --- | --- | --- |
| TokenSim论文 | arXiv:2503.08415v2，2025 | 研究方法与其特定真机验证范围 |
| 上游main | `a94554a0bc10053da4d6306008fee3d982280f1c` | 本工程吸收的通用能力和兼容性基线 |
| 上游hbf | `0b8d75184f404ab95b69dc0e003ad5623946db0d` | HBF扩展来源与论文专用快照 |
| tokensimHBF | 2026-09-24本地研究快照 | 本发布文档描述的工作树；未创建发布commit/tag |

上游后续版本可能修复或改变这些行为。下文针对代码和建模假设，不推断作者动机，也不以代码问题直接否定整篇论文。

## 先说明继承了什么

TokenSim提供了离散事件仿真、连续批处理、分页KV管理、抢占/重算、并行布局、连接器和结果输出等基础。当前main还已有模型/设备目录、实测算子表、MoE、TP/PP/DP/EP和拓扑支持。这些不应被包装成tokensimHBF从零新增的功能。

HBF分支已有HBF卸载介质和Mooncake路径。tokensimHBF的重点是将其通用化、修正结构和语义不一致，并增加模型状态表达、成本归因与可复核验证。

## 已确认的代码与建模问题

### 1. HBF快照的模型几何与字节数不够可靠

**对象：hbf快照；不能泛指当前main。**

旧KV计算从`hidden_size / attention_heads`推导head_dim，并通过旧模型表推KV头数，无法表达显式head_dim和MLA潜向量。以仓库自带配置的Qwen3-32B为例，旧值为160KiB/token，按显式head_dim和KV heads计算应为256KiB/token，差1.6倍。KV字节数会同时改变容量、抢占、传输量与卸载时间，不能靠最终时延系数补救。

旧权重估算还包含固定词表/FFN比例、MoE矩阵数量和固定dtype假设。**main已经提供了更细的参数量计算**；tokensimHBF复用这一基础并补充MLA、逐层混合和递推state，而不是重新声称这部分全部原创。

- 原始位置：[hbf CacheConfig](https://github.com/pku-lemonade/TokenSim/blob/0b8d75184f404ab95b69dc0e003ad5623946db0d/TokenSim/config/cache_config.py)。
- 修改入口：`TokenSim/config/model_config.py`、`cache_config.py`、`layers.py`和`data/models/`。
- 验证：`tests/test_mla_models.py`、`test_hybrid_models.py`；结构/参数量测试不等于推理时延已校准。

### 2. HBF与SSD没有始终保持同一语义

**对象：hbf快照。**

原连接器对HBF完整prompt命中放宽了最后一块重算，而SSD保留重算，造成对照不对称；HBF命中token又可能落入DRAM命中统计，和另一个分层计数不一致。另有tier条件使HBF保存路径忽略异步/重叠配置。这些都应修正后再解释介质收益。

- 原始位置：[hbf Mooncake连接器](https://github.com/pku-lemonade/TokenSim/blob/0b8d75184f404ab95b69dc0e003ad5623946db0d/TokenSim/kv_transfer/connectors/mooncake_store.py)。
- tokensimHBF统一最后块计算规则、按介质正确分类命中、由配置决定异步行为。
- 验证：`tests/test_mooncake_simulator.py`中的HBF/SSD一致性与加载路径场景。

### 3. 硬件方案与连接器配置耦合

**对象：hbf快照；其中一部分是研究范围取舍。**

少数硬件/显存预设由连接器反向覆盖硬件参数，不利于增加新GPU或新接入结构；部分旧算力表还混用了不同精度的峰值。HBF负载路径默认通过存储网络时，介质很快也可能被链路封顶，这本身可以是合理假设，但必须显式可见。

tokensimHBF把硬件变体移到`base_device / hardware_overrides`，按dtype与来源记录参数；把张量驻留、介质、接入链路与卸载路径分开。`offload_protocol`可配置，预设作为可覆盖的数据起点。它仍包含静态共享带宽等近似，没有宣称任意互连结构都精确。

### 4. 将一个真实attention调用拆成多个查表调用

**对象：所比较的main；对整批单kernel执行的后端尤其重要。**

原实现按context桶分别查表再求和。当真实后端把整个ragged batch放进同一次attention调用，而表中每次调用含固定成本时，这会重复收费。它不是所有后端都必须采用同一种分组的证明。

- 原始位置：[main attention合成](https://github.com/pku-lemonade/TokenSim/blob/a94554a0bc10053da4d6306008fee3d982280f1c/TokenSim/latency/operator_table.py#L246)。
- tokensimHBF提供`ragged`选择，保留默认`bucketed`以维持上游对照；具名数据包可以进一步描述异质batch成本、图捕获协议和插值域。
- 仅改成“平均context一次查表”仍不是完整解法。后续发现波次边界与分布覆盖问题，已在v6测量包和分层profile中修正；这种局部误差曾放大为thinking的P90偏差。

### 5. 用FLOPs比例放大整个矩形attention耗时

**对象：所比较的main计价公式。**

旧prefill表假定query长度与KV长度相同。命中长prefix后，它按FLOPs比放大整段延迟，固定开销也一起被放大。单query若仍按逻辑prefill走这条路径，偏差会更明显。

- 原始位置：[main矩形缩放](https://github.com/pku-lemonade/TokenSim/blob/a94554a0bc10053da4d6306008fee3d982280f1c/TokenSim/latency/operator_table.py#L379)。
- tokensimHBF增加可选`prefix_attention`表与相应工作量，按数据包声明的query形状选择内核；MLA不自动套用普通attention规则。
- 当前测量包覆盖这条路径；无表的旧模式仍可能使用近似，不能将“有新接口”表述为所有设备都已补测。

## 能力缺口不等同于代码缺陷

MLA、混合/线性attention、任意新内存层和硬件派生超出某一版本的原始范围，并不自动构成“原作者实现错误”。tokensimHBF新增的是这些研究方向需要的结构与状态表达。是否精确，仍取决于计算路径、测量数据与验证范围。

同样，tokensimHBF没有完整GPU warp/cache模拟、NAND电路/FTL模型、任意动态网络竞争、DSA/indexer、完整MTP/投机或多模态路径。对这些研究问题应选择更合适的底层工具，而不是继续堆配置假装覆盖。

## 本项目早期测试流程的问题，也要公开说明

以下问题来自接手后的实验/校准流程，**不应算到原TokenSim作者头上**：

- 用了不对应真实运行的KV容量：11846块与日志12086块不一致。
- 在回放时钟启动后才生成长prompt，导致实际发送时间偏离计划。
- 将服务图捕获与独立kernel计时协议混用。
- 从端到端TPOT残差反推固定step开销，混入排队/批次效应。
- 环境采样缺温度、功率上限和限频原因，不能由重复性直接排除系统偏差。

这些已分别通过容量门禁、实际到达重放、匹配采集协议、独立单步校准、环境监控和完整失败项导出改进。仍存在的历史证据缺口保留为未知，不回填、不将失败样本删除。

## 为什么不能给出“比原版准确多少倍”

目前没有对所有框架用同一模型/硬件/软件版本/trace做完整公开横评。修复过程中的88%或15%等历史误差来自本工程的早期适配版本，不能贴成“原版TokenSim原封不动的误差”。本发布只展示本工程同一验证流程的改进，以及可定位到固定上游版本的代码事实。

完整项目纠误档案位于工作区的[对原tokensim和branch的纠误.md](../../../对原tokensim和branch的纠误.md)，其中保留更细的模型数据和历史验证记录。
