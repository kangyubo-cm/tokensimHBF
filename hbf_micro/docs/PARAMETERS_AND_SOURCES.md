# 参数来源、研究假设与未定项

以用户提供的PDF副本为本轮依据，路径和SHA256见`profiles/sources.json`。下表中的论文/roadmap值是其设计或评价条件，**不是已经量产的统一HBF规格，也不是本模拟器的真机校准**。

| 参数/事实 | 值 | 来源 | 本轮处理 |
| --- | --- | --- | --- |
| FlashAccel geometry | 8die/stack，96planes/die，256blocks/plane，256pages/block，4KB/page | FlashAccel p5、p9 Table2 | 文件原单位保留；示例解释4KB为4096B时，算得192GiB/stack，而原文写192GB |
| FlashAccel tR/tPROG | 4µs /75µs | p9 Table2，引XL-Flash参考 | 可作研究媒体时间；非器件测量保证 |
| FlashAccel额外SRAM | 32KB/plane＋8MB base，总32MB/stack | p9 Table2 | 与NAND page/cache register分开；KB/MB二进制解释须单列假设 |
| FlashAccel stack读带宽 | 768GB/s | p9 Table2 | 作为总吞吐校准目标，不能同时当每个内部hop带宽再重复收费 |
| HBFlex geometry | 16die/stack，32planes/die，512blocks/plane，512pages/block，4KiB/page；6stacks/GPU | HBFlex p4、p9 §6.1 | 几何直接推得512GiB/stack；不要把16dies叫16个独立HBF package |
| HBFlex tR/tPROG | 4µs /75µs | p4、p9 | 同上 |
| HBFlex stack读/写带宽 | 488GB/s /27.2GB/s | p9 §6.1 | 总吞吐参考目标；未给出每一条TSV/PHY的独立速率 |
| HBFlex base SRAM | 40MB/stack | p6、p9 | 单位MB保留；实际bytes解释需冻结。原项目40MiB是研究约定，不能回写成论文原文 |
| HBFlex eviction/GC阈值 | 90% /95% | p9 §5.4 | B2 reference参数；v0.1 greedy reserve策略没有假装实现这两个阈值 |
| 外围组织 | per-die vs base-die peripheral | Roadmap pp24–25 | 原图标题与caption的Type编号互换；用结构名称避免歧义 |
| H3/H2F/package | GPU-HBM并行，HBM-HBF可并行/串行；另有D2D/SerDes提案 | Roadmap pp42,74–75 | 不等同“HBM天然UCIe”；须显式选接口与计费边界 |
| Roadmap层级访问示意 | 99/100ns等 | p28 | 与4µs NAND tR不在同一可靠粒度；不能拿来替代NAND array sensing。其归属作为待澄清的层级访问假设 |
| base-die轻处理 | roadmap有logic/offloading结构 | p45 | 无给定算子、吞吐和延迟，not_modeled |
| Kimi K3结构 | 93层=69KDA＋24MLA，NoPE；896 routed/top16/2 shared；latent3584、hidden7168 | K3 pp3–7,11 | 已记录结构事实；完整head/dtype/latent cache维度仍需checkpoint |
| Qwen3.8结构 | 3GDN:1QSA；r4、K2048、indexer4Q/1K、head128/rotary64 | Qwen pp2,4,6–9 | indexer压缩≠core KV压缩；metadata与完整KV分开 |
| Qwen GR/ngram | GR4分支、FP8 residual选项；额外51B ngram参数，Layer2 | Qwen pp1–2,14 | 辅助流量不能免费忽略；完整原语未建模 |

## 仅研究/测试假设

- toy geometry、tErase=1ms、每plane一个page register＋一个read cache register、固定scalar时延、FIFO、单次完整page program后必须erase；这些用来测不变量，不冒充真实器件完整命令集。
- 示例PathHop的带宽/时延、是否全双工、busy-domain、peripheral lane数量、同stack GC、全局阻塞GC、一个copy/merge buffer、一个block OP reserve均为明示研究设置。
- 原项目H2F512GB/s、效率0.9、穿越0.1µs、GPU入口8TB/s等属于先前研究方案的假设；本轮不自动继承为HBF器件参数。
- 真实tBERS、partial/cache program限制、每die命令通道、page/cache register细节、TSV分配、PHY协议开销、温度/老化、ECC/read-retry、坏块、P/E上限均未独立确定。未知值为null/not_modeled，调用依赖未知时延的功能会拒绝。
- 100K SLC P/E是论文引用的一般参考，不是当前HBF寿命保证；没有负载和磨损校准，不输出寿命天数。

`reference_parameters.json`是**来源注册表**，不是可以不看缺项就直接运行的完整profile。`model_facts.json`也不是可运行checkpoint；`full_model_ready=false`必须保留直到缺失字段与真实实现绑定。

## 参数校准与可信度

先用解析不变量校验实现，再用文献图表重建其条件做reference consistency，最后用可获取的真实器件/RTL/微基准校准。三个等级分开报告。拟合与留出数据分开；同时扰动不确定参数，看结论方向是否稳定。准确复现一个吞吐点不证明GC尾部、寿命或其他模型准确。

对于当前代码，29项以上小测试只说明已覆盖不变量；不能继承tokensimHBF在A6000/Qwen3-8B上的5%附近误差到HBF或Kimi/Qwen新模型。

寄存器page→cache复制时延默认`null`，需要该服务且未配置时拒绝执行；仅不变量fixture显式选择`0s`理想化对照，不把未知物理时延默认为零。
