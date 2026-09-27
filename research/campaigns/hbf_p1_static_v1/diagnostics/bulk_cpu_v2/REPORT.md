# 现实执行速度：HBFstudy对照与加速候选（2026-09-27）

## 用户目标与约束
QPS属于模拟世界，不是现实墙钟限速器。当前目标是大幅减少宿主CPU执行时间，保留完整官方trace、4QPS、模型、精度、TP/DP、有限容量、LRU、脏写回、时序及主要观察结果。M1/M3优先。当前正式60项和所有冻结worker未修改、未重启。不得把再次从头重跑的代价隐藏在“提速”中。

## GitHub实际比较
已读取用户私有仓库kangyubo-cm/HBFstudy-reproduction和HBFstudy-research-archive。后者workspace/tokensim/TokenSim/llm/llm_engine.py的dynamic_batch直接调用latency_backend.estimate_step_latency；roofline.py缓存确定性的_timebreakdown。不能将它与当前附加了finite memory process_step的路径视为只改模型名。
进一步读取phase17的GDN/KDA扩展：它已有Kimi Linear、递归状态、typed-memory和真实容量/恢复逻辑，不是完全不建模存储。common/architecture_backend.py按模型返回的component flops/read/write bytes逐算子算max(compute,bandwidth)，并通过hybrid_memory.before_compute等计入状态复制/流式等待。其模型README中的Kimi Linear为TP8；当前M3为TP2DP4。我们的额外开销是逐rank/层/专家/缓存tile和传输波次的执行，而不仅是GDN/KDA本身。未独立定位用户所说7–8小时对应的具体case，因此不能把该时长当相同配置的配对基准。

源码入口：
- https://github.com/kangyubo-cm/HBFstudy-research-archive/blob/main/workspace/tokensim/TokenSim/llm/llm_engine.py
- https://github.com/kangyubo-cm/HBFstudy-research-archive/blob/main/workspace/tokensim/TokenSim/latency/roofline.py
- https://github.com/kangyubo-cm/HBFstudy-reproduction/blob/main/phase17_model_architectures/README.md
- https://github.com/kangyubo-cm/HBFstudy-research-archive/blob/main/workspace/reproduction/phase17_model_architectures/common/architecture_backend.py
本目录reference/architecture_backend.py是只读参考副本；HBFstudy原目录未修改。

## 新诊断与候选实现
当前native路径的M1/A2、batch8、8192输入等长上下文仍大量执行cache miss。最初4096输入+24decode探针resident-only KV batch=0；旧fast path无法覆盖小SRAM的缺失场景。profile只用于定位，不以带profile的墙钟作最终加速倍率。
新增默认关闭的TOKENSIM_CPU_SERVICE_PACKETS候选：
1. 复用已求解的idle transfer effect，预合并资源行，避免重复Transfer/Reservation包装。
2. 只延后可加统计的更新，在物化、步骤结束等观察边界刷新；缓存/LRU/时序即时推进。
3. KV读流支持有序miss、dirty eviction和读后消费，保留原容量、字节、访问顺序。
4. 对空闲primary单总线直接计算读写串行服务时间，保留read→write等待与计数。
保留参考回退；不改硬件、placement、路由、QPS，不引入科研机制。

14项不变量/既有native测试通过；最终6对长上下文核心步对照全部通过（整数一致，浮点rel1e-9/abs1e-12），证据direct_primary/paired_results.json。这些不是正式完整trace，也不是与真机精度验证。

| 模型/架构 | 候选相对当前native的CPU倍率 | 范围 |
|---|---:|---|
| M1/A2 | 1.155 | B8, input8192, 64decode |
| M3/A2 | 1.219 | B8, input8192, 64decode |
| M1/A3 | 1.071 | B1, input16384, 128decode |
| M3/A3 | 1.166 | B1, input16384, 128decode |
| M1/A1 | 1.151 | B1, input4096, 32decode |
| M3/A1 | 1.269 | B1, input4096, 32decode |

结论：此候选降低了一部分真实CPU成本，但仍没有实现数量级加速。不要仅因这些结果再迁移/重启正在运行的正式实验。更大的总CPU收益需将整段内存执行编译为紧凑状态转换计划，或建立经过验证的较粗系统后端；不能直接删除finite-cache或套用旧项目的经验延迟系数。

## DP并行：优先首组结果的独立路径
当前M1/M3为TP2DP4，DP使用稳定session hash，跨DP无动态共享队列。可以在保持完整到达时钟和原请求ID的前提下，按原DP归属分别执行，再合并原rank结果。不能改成四个各4QPS的新节点，不能重新编号请求，不能复制同一请求到多个分区。所有分区完整才算整个case完成。
非正式12请求顺序等价检查：M1/A2和M3/A3的原运行与4分区合并，请求时延/输出/每rank内存计数一致。它证明当前小例的独立性，不等于全生产trace已验证。实际四进程墙钟测试单独保存在parallel_dp/results.json（完成后读取）。
DP并行会给一个case更多CPU，因此可以缩短首个完整case等待；固定整机资源下，它不自动减少全矩阵总CPU成本。当前只做诊断，没有向正式队列派发DP分区、没有停止任何正式worker。后续必须补齐完整计划身份、四分区归并与独立结果验收后才可用于正式迁移。

### 实际DP并行结果
本机四核池已有4项M5后台实验，测试子进程仍限制在0,2,4,6；不使用额外核心。包含启动/初始化的12完整请求短回放：
- M1/A2：串行30.433s，4分区并行16.960s，1.794倍；科学对照通过。
- M3/A3：串行7.278s，4分区并行5.876s，1.238倍；科学对照通过。
这不是完整trace，也不是空闲服务器的测量。顺序CPU分解得到的3.58/3.31倍只是假设无启动/竞争时的计算上限，不能替换实测墙钟1.79/1.24。

## 当前决定
以上候选保留为默认关闭的开发能力；没有迁移任何正式case。新C模块未编译/部署到服务器。当前正式仍运行已冻结76ad与保留的旧版本，不能宣称已经享受本轮新加速。当前用户交付优先级问题仍待答复（先首组完整M1/M3对照，还是全M1/M3总工期）；未因等待答复停止现有实验。
下一步的大幅总CPU优化设计见NEXT_FAST_EXECUTOR.md；它是待实现的路线，不是已完成产品，不保证未测的倍率。
