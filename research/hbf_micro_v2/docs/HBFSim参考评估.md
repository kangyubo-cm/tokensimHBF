# HBFSim 对本项目的可复用价值与边界

阅读对象：用户提供的HBFsim.pdf（arXiv:2609.09800v2，2026-09-18，16页）；另核对SlugLab/HBFSim源码提交`2a9d62323f464cdb16b8c85d1a5d31ce1c020f81`。论文版本与较新的仓库能力分开，不把两者混成同一次验收。只读取参考源码，没有运行它的安装脚本、GPU注入或新大实验。

## 判断

有直接帮助。保留tokensimHBF系统层与独立hbf_micro分工；HBFSim最适合提供媒体层独立参考、详细/快速路径的连接方式、异步完成语义，以及后续热—可靠性扩展。不是仅因模拟架构不同就排除参考，也不需要因此把主项目改为PTX注入器。

## 具体能借鉴什么

| 资料中的做法 | 对我们的具体用途 | 不能直接继承的部分 |
| --- | --- | --- |
| 在线MQSim只取flash-media路径，避开SSD主机栈（论文§4、§7–8） | 小规模plane并行、program/read冲突、GC复制/擦除的独立差分参考；可作为第二个micro backend | NVMe驱动、page fault、host page-cache和扫描开销不是片内HBF媒体成本 |
| Detailed reference + calibrated fast path + sampled reference（仓库hybrid_model.hpp、calibrator.cpp） | service table之外保留不支持域、置信/误差分区和关键窗口详细回放；新形状离线补表 | 不能让完整生产trace遇到miss就逐page调用micro；其采样机制不直接搬到我们的全trace主循环 |
| issue与first dependent consumption分开（§4.2） | MemoryOp issue/ready与GPU消费依赖分开；暴露stall由依赖图求出 | 当前fast backend是串行layer参考，尚未实现异步prefetch/消费依赖预测；不能把全部媒体时间称实际GPU停顿 |
| capacity mode用有限HBM frame cache，dirty eviction明确写回（§4.5） | 检查HBM固定state预算、权重驻留、HBF backing reservation、脏数据生命周期 | 虚拟范围大不代表全部数据驻留或已真实访问；命中率不等于加速 |
| 每次read/program/erase产生能量，再经共享封装热模型反馈服务率（§4.3） | 后续增加热状态条件和服务表分区；保留GPU/HBM/HBF/base节点与能量消费者对应关系 | 不能复制其温度阈值、功率或224-state ROM到另一封装；本轮thermal仍not_modeled |
| retention损伤、read disturb、refresh读改写进入同一队列（§4.4） | 将GC复制、refresh、retry及host program分别计量；后续WAF/寿命分析不只看GC | P/E次数不是寿命天数；Ea、温度、保留条件、read disturb阈值需独立来源 |
| modeled/service/wall/overhead四类时间（§5） | 报告目标系统虚拟时间、模拟器CPU与wall吞吐；提速收益只指host执行效率 | 不把模拟器跑得快，解释成HBF设备性能更好 |

## 与Hybrid模型直接相关的启发

论文“主要流量读多写少”的观察主要针对权重与共享KV，不能直接套给KDA/GDN的可变recurrent state。应分别统计weight、S/conv、globalKV/latent、index/tail、GC和refresh。HBF-direct与有限HBM中的fixed-state residency尤其需要单独对照。

MoE路由决策数、去重expert demand、实际NAND读页和最终GPU阻塞必须分开。论文Qwen3-30B的batch8/16去重需求倍数不是Kimi K3或Qwen3.8的通用路由分布。

论文批评的是固定GPU访存/指令trace无法随新存储配置改变执行。我们的官方生产trace记录请求到达和长度；tokensimHBF重新调度batch并生成内存需求，二者不是同一种trace重放。仍必须承认匿名请求trace不能恢复真实QSA索引和专家路由，当前使用显式研究假设。

## 几何和字节：最值得实际核对的地方

- 仓库`OCP_PAGE_CAPACITY_ALIGNMENT.md`和`GEOMETRY_AND_BYTE_SCOPE.md`记录：4KiB NAND page与64B读命令不是同一层粒度；不能把逻辑尾部字节、媒体页、base/fabric字节混为一个量。我们已有logical/physical分离，应继续保持。
- OCP bank不自动等于物理NAND plane。它们将bank映射到MQSim plane的方案明确标为工程投影。不能据此把HBFlex的32planes/die改成16，或说哪个是唯一真实结构。
- MQSim channel分组能表达stack身份，但不是已经模拟base die、HBM、relay、PHY或封装。当前hbf_micro仍保留独立路径资源。
- 所读取的`nominal.json`仍为16KiB page、32channels、8dies/channel、4planes/die；是工程profile，不是可直接覆盖我们4KiB参考配置的规范值。
- 所读取MQSim适配器将erase设为program_latency×10；这是实现假设，不是产品tBERS来源。我们1ms擦除假设不能因为碰巧相同就升级为实测。

## 必须正确理解它的验证

1. 论文0.152%对应1000µs与200µs注入之间的800µs增量，并非绝对HBF访问误差；论文说明仍有14.3–14.9µs的额外路径偏移（§6.2）。
2. vLLM例子的注册范围是一个tensor的前16KiB，24/2304个fused-MoE launch被建模；输出一致不等于覆盖全部模型访问（§8）。
3. 仓库六个校准断点全部用于拟合，明确不是held-out cross-validation。我们继续保留未参与拟合的留出集。
4. Dell CD8P提供真实SSD/host paging参考，不是真实HBF。论文自己区分vmem端到端曲线和片内媒体模型。
5. 论文D6预取统计没有进入详细时序/争用路径，不能把其减少等待读次数直接换成已证明的运行时间收益（§4.6）。

## 当前采用顺序

本轮直接采用边界原则：媒体/链路字节分开、服务/消费时刻分开、校准/留出分开、host wall/虚拟time分开；补充thermal、retention/refresh、ECC等not_modeled声明。将MQSim列为后续独立差分参考，不把本次service-table自验证提升成器件实测验证。

不在本轮另起完整HBFSim部署、全模型PTX注入、热模型或新科研机制，也不启动旧128-case。完成当前性能诊断后再评估需要补的少量独立媒体窗口。

源码入口：https://github.com/SlugLab/HBFSim/tree/2a9d62323f464cdb16b8c85d1a5d31ce1c020f81。

## 已发现的直接对应问题

当前service table的新留出集中，最大81.0%的误差来自混合排队场景，而大传输无背景队列留出最大4.88%。一项有界诊断把同一case的load_skew从1.2改为2后，实际上也改变了背景hot-page集合与重复写依赖；不能把这两种局部性压成一个连续标量。HBFSim的AccessClass另列locality_bucket为我们提供了直接参考。现阶段将这种混合队列/局部性插值列为未通过区域；当前完整case性能诊断采用queue=0的串行layer参考，不能据此宣布异步混合队列也已验证。
