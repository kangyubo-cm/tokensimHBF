# 实现、假设与使用说明

## 1. 参考policy

| Policy | 实际实现 | 明确限度 |
| --- | --- | --- |
| naive | 对象局部放置、即时out-of-place program、greedy blocking GC | 作为简单对照，无免费缓存/预取 |
| flashaccel_like | 静态跨plane条带及对应读组wave统计 | related-work-inspired；没有逐细节复现FlashAccel的HBM offload与完整hyper-page控制器 |
| hbflex_like | 基于已到达访问的load hints进行放置、lifetime-cohort优先block packing、有限相邻同页写合并、显式reclamation | 没有用未来真实路由；没有伪装成完整HBFlex的replica/prefill-aware后台控制器 |

三个policy都通过实际physical commands产生read/program/erase、program-read冲突、layout imbalance、按tR划分的读事件bins、GC/WAF和逐block erase count。logical host bytes、page-program bytes、GC copy bytes分开；DISCARD不等于erase。写合并保留全部host ingress字节及原始完成receipt。

## 2. Detailed → fast

`sweep.py`生成32,400个小场景，变化operation、size、active planes、skew、读写比、queue与policy。另测45个1/P/2P程序波次断点，得到无后台排队的program-wave曲线。

训练核为单stack参考，4KiB page、tR4us/tPROG75us借用论文值；tBERS1ms、register copy0.1us、internal/base/PHY各64GB/s是研究假设。小容量几何用于服务内核，不能把它说成完整512GiB产品校准。额外512-page/block GC曲线分别测有效页copy与erase；其数据不是从SSD主机端到端时延直接搬来。

`ServiceTable.query(ServiceQuery(...))`查询/插值，所有时间为秒，size为字节。表在同一Python进程内共享；每个查询器使用有界LRU。大型read用固定量子组合，write用已标定整数program waves，查询不创建物理页对象，不调用detailed micro-sim。超出planes/skew/queue范围拒绝；尺寸外推/组合明确标注，误差界为null，不能说无限范围已验证。

无后台队列的program曲线与一般混合队列插值是不同适用域。最终新留出集仍有失败区域，尤其skew同时改变hot-page集合与写依赖。当前系统后端使用queue=0的串行layer参考；这不是异步重叠和mixed memory queue已通过验证。

关键窗口使用`hbf_micro.replay.replay_window`，输入语义对象与依赖、初始对象和明确policy，输出物理commands、资源timeline、原始op receipt、读wave与GC/wear。默认上限10,000 semantic ops/20,000物理commands；不以完整trace自动回退逐page detailed模拟。

## 3. 模型与系统接入

官方config已锁定revision，见sources/*_source.json。Kimi K3保留69KDA+24MLA、MXFP4 routed experts及BF16其他主要权重；Qwen3.8采用官方BF16版本、36GDN+12QSA。视觉和MTP不在本轮文本推理范围。

重要修正：K3虽然NoPE，官方代码仍保留64维unrotated shared key；采用压缩latent布局时是512+64=576，不能只因NoPE就删除64维。HF参考实现展开KV与这里的吸收式压缩布局不同，后者是明确选择的推理布局。

KDA/GDN prefill按chunkwise/parallel WY与state propagation记工作量，只在chunk/调度边界发布最终S与conv；不把decode循环复制L遍。FP32 S、卷积存储slots、Qwen key/value head不一致分别记账。QSA index keys与incomplete tail按因果四token边界更新，core KV不除以四；层间R→G/G→R主要传activation，同一request的P/D交接必须覆盖同一token边界全部状态组。

`hbf_service`是新增可选后端。原tokensimHBF request、动态batch、prefill/decode调度、分页容量和TP通信保持；模型配置声明所需backend，避免误用旧generic backend。旧memory_system_profile不能与该后端叠加计费。模型身份与semantic profile必须一致。

GPU耗时是新模型的分析式原语/roofline参考，尚未进行GPU算子表或真机校准；不能继承Qwen3-8B/A6000的旧误差。Kimi routed FP4吞吐借B200 FP4峰值并使用显式效率假设；转换、准确kernel tiling与部分辅助算子时延未建模。

静态放置默认：HBM-only全HBM；HBF-direct将weight与KV/state放HBF，有限fast buffer保留；co-located/cascade保留144GiB固定权重HBM replica预算和16GiB recurrent/conv state预算，globalKV/index仍在HBF，state的HBF backing capacity保留。最大256请求下fixed-state quota会检查。它是可审阅的简单放置参考，不是无限命中或新的缓存机制。

串行参考保留layer服务边界，避免把93层合成一个能全并行的物理读。GPU计算、HBF服务、host ngram传输、通信分别报告；不宣称所有媒体时延就是可异步重叠执行下的实际GPU stall。后续可借HBFSim的issue/consume模型补依赖边界。

## 4. GC与未建模项

Detailed路径实际复制有效页、program与block erase，具有逐block磨损分布。快速路径用详细copy/erase曲线和常数空间free/physical-program ledger计GC；当前victim live fraction=.25是显式研究假设，按每stack一个有限copy buffer组合GC波次。它不是学习到了真实HBFlex稳态victim分布；fast逐block wear为null。

快速GC必须满足：initial occupied + foreground program + GC program − erase bytes = remaining programmed bytes；free erased bytes不为负。实际victim分布、异步后台GC、wear leveling、retention/refresh、read disturb、ECC/retry、封装热耦合仍需补充，不能由当前结果给出寿命天数。

QSA真实索引与MoE真实路由无法由匿名到达/长度trace恢复；当前分别采用因果budget语义及独立均匀top-k的expected union。Ngram host bytes与PCIe传输计入；CPU hash、随机DRAM访问和预取重叠时延未知。GR/AttnRes是显式分析流量，准确kernel访存仍未校准。

## 5. 性能与复现

完整生产trace沿用四份已校验的官方trace q4计划：全部请求和长度保留，仅统一按比例缩放到达时间，保留不规则到达；无第二次缩放，无过滤长请求。manifest保存原trace/plan SHA及请求/token总量。

`tools/profile_case.py`运行一个明确标注的CPU诊断case，检查完整请求与输出token守恒，保存虚拟时间、host wall/CPU/RSS及有限cProfile窗口；不登记为正式32格结果。`tools/scaling.py`测真实TokenSim调度器+fast backend，13/20/26/32/40/52 workers，各单进程单OS线程；同一固定2048-request诊断工作负载连续30秒，避免静态任务分片导致快核提前空闲。双轮顺/逆序，按全机steps/s中位数自动选并发；scheduled tokens/s也记录。首轮初始化由barrier排除，后续重建case开销保留，所以结果是这个CPU工作负载的并发选择，不是硬件GPU吞吐。

源码优化包括：依赖DAG等待者去重及剩余计数、按parent一次归并统计、共享不可变service table、有界shape缓存、禁用无界step log、仅prefix-off fast路径复用已释放物理块对象。旧默认分配顺序保持，不热改已冻结历史实验。

正式32个候选尚未执行。性能诊断使用相同case配置的完整trace，不自动升级成科学结果或主会话审批。


## 科学解释上的额外边界

当前fast字节计数是一个对称TP rank的参考量；不能直接把它当全节点8卡流量。动态路由/异构分片需额外逐rank建模。权重、KV和fixed-state的容量已建账，但GPU kernel工作区/片上scratch的完整峰值尚未闭合；其容量可行性不能由现有预检自动推定。快速路径也尚未精确实现跨步dirty page驻留与逐对象subpage RMW；详细窗口中的这些流量不能不加区分地视为全trace快速路径已精确复现。

完整traceA诊断中，粗GC参考占预测系统时间约93%，主要来自显式victim=.25及单stack copy资源假设。这使该次虚拟耗时不能用作真实HBF性能结论。它是CPU性能诊断与假设敏感性的证据，也是正式放行前必须独立核对GC资源/生命周期的原因。
