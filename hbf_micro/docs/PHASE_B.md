# Phase B：Kimi K3 / Qwen3.8的语义primitive与handoff

本轮交付参数化的**流量原语**及合同，不声称已支持两个完整checkpoint或复现GPU kernel。`primitives.py`不指定plane；placement由tokensimHBF决定，physical mapping由hbf_micro决定。默认fixture的头数、维度、dtype、chunk大小是测试假设。

## 论文明确的结构

- Kimi K3：93层，69 KDA＋24 Gated MLA；3:1 pattern外再加最后一层MLA。MLA为NoPE，不能添加旧DeepSeek/Kimi其他版本的RoPE缓存项。KDA为逐channel衰减，K3使用下界−5的log-decay和full-rank输出gate。prefill为chunk内并行、chunk间状态传播；FlashKDA优化不能简化成逐token写传统KV。[K3 pp3–5,11,17–18]
- Qwen3.8：3 GDN＋1 QSA，GDN的decay是逐head标量，不能把KDA逐channel gate直接套用。GDN同样保留递推矩阵和短卷积历史。[Qwen pp2,4]
- QSA：r=4压缩**索引器key**，4 query heads、1 key head、index dim128，其中64维partial RoPE；先average pool，再RMSNorm/partial RoPE。K=2048对应最多512个完整micro-block，展开到原始token后做core attention，最后不完整block的tail始终包含。**core KV不因indexer r=4就缩为1/4。** [Qwen pp6–9]

## Primitive定义

令H_s为状态头数，d_k/d_v为每头维度，b_s为状态元素字节；本地rank的递推矩阵大小`S=H_s*d_k*d_v*b_s`。卷积历史大小由实际q/k/v宽度、kernel width与dtype分别求和，不能从hidden/heads倒推。MLA的NoPE潜缓存每token为`d_latent*b_kv`。QSA core KV每token为`H_kv*(d_key+d_value)*b_kv`，index cache另算`floor(L/r)*d_index*b_index`。

| 原语 | 读 | 写/生命周期 | 必需的因果边界 | 代码状态 |
| --- | --- | --- | --- | --- |
| KDA/GDN prefill | 当前层权重、输入chunk；resume时读前缀S与conv | 最终S、conv、输出activation；不创建逐token普通KV | chunk间递推；最后state覆盖准确token边界 | `recurrent_prefill`；resident-across-chunks是显式假设，kernel scratch/内部state spill另待profile |
| KDA/GDN decode | 同层固定S和conv、当前输入/权重由系统算子流补齐 | 同一private S/conv的新版本，大小不随L增长 | 读旧state→计算→写新state；物理上不能对NAND免费in-place更新 | `recurrent_decode`的state流；GPU计算和完整权重流量不在fixture中 |
| MLA prefill | 投影/全局attention读tile取决于实际kernel | 写NoPE latent cache；不是展开的每head K/V | 每块cache发布后才可被消费者读取 | `mla_prefill`实现cache发布；prefill读tile与投影流明确not_modeled |
| MLA decode | 历史latent＋本token新latent | append一个latent，不复制整个历史 | append完成/可见性与query消费 | `mla_decode`；投影/gate权重需独立原语 |
| QSA prefill | 压缩index keys；仅完整且因果可见的选中blocks＋tail | full core KV、完整index keys、未完成index tail | pool在RoPE之前；未完成block不进入完整block top-k | `qsa_prefill`＋`qsa_prefill_with_reads`；选址必须显式提供，真实fused-kernel tiling未标定 |
| QSA decode | 历史index keys、partial tail、所选原始KV块＋mandatory tail | 新core KV；跨r边界时发布压缩index key并释放旧tail，否则更新tail | 部分组→完整组的转变；无未来block读取 | `qsa_decode`及`qsa_decode_reads` |
| recurrent→global | 前一层activation | 下一层自身cache，不能把S转换成KV | producer activation ready→consumer input | `layer_boundary`；可alias现有output以免重复写 |
| global→recurrent | 前一层activation、下一层自己的S/conv | 下一层private state更新 | 不能把全部历史KV塞进下一层state | 同上 |
| MoE expert traffic | 真实top-k/union对应的expert weight、scale；shared专家另列 | 只读权重生命周期长；routing/activation短 | routing完成后才知道可读取哪些专家，不用未来路由预取 | `expert_traffic`提供显式expert IDs；无真实路由时必须标synthetic |

`qsa_prefill_with_reads`是因果语义参考，并不宣称精确模拟特定融合kernel的重复读取。稀疏top-k地址不能仅由长度trace恢复；缺少真实indexer分数时使用明确标注的受控地址模式（均匀/热点/相邻块），而非伪称真实Qwen访问。

## Prefill→decode handoff合同

对同一request、同一token边界B，完整集合至少包括：

- 所有KDA/GDN层的最终S和短卷积状态；
- 所有global层的MLA latent或QSA core KV；
- QSA完整index keys及partial-tail/压缩器状态（若存在）；
- 逻辑paged-cache元数据、有效长度、版本和TP/head layout；这些控制信息不能默认免费且无限。

`StateRef`分别记录version、token_boundary、size、precision、producer和layout；`HandoffBundle`检查边界一致、required roles与**全部required object IDs（含每层/每shard）**。压缩index key的条目数floor(B/r)不等于其覆盖的token边界B，二者必须分开。

`handoff_fence`只保证状态发布和可见性。GPU forward完成、跨节点网络和TP重排仍由tokensimHBF建立依赖。same-device handoff不自动收费一次大拷贝；P/D disaggregation需要显式选择源/目的placement、head布局和copy/网络操作。不能在handoff预读一次，又在decode读相同state后不加区分地重复计费。

K3报告将KDA state与MLA cache放进共享paged pool，但这只是管理单位统一，绝不表示两种数据语义相同；1024–6144 token的逻辑cache block、示例512-token hash endpoint也不是NAND的4KiB page或erase block。跨请求复用还要求每个KDA组都在相同B有immutable checkpoint；命中时复制到private state，不能修改共享snapshot。[K3 pp22–24]

## 不可遗漏但不冒充已完成的辅助流量

K3的routed专家运行于3584宽latent空间，而2个shared专家保留7168 full-width；还要单列down/up投影、归约与gate，不能把所有专家当同一尺寸。[K3 pp6–7,11]

K3的Block AttnRes会读取跨block activation；Qwen的GR有4分支且报告FP8 residual存储选项；Qwen还有Layer2的51B参数n-gram表及host prefetch。它们不是KV，也不是普通MoE expert traffic。第一版完整模型适配前必须补独立对象/生命周期/placement；本轮参数化primitive未实现这些完整算子流量，列为not_modeled，不把其流量设为0。[K3 p24；Qwen pp1–2,14]

MTP/投机、视觉、GPU数值计算与kernel scratch本轮不实现。K3的decode projection replay是其已有推理机制；后续若研究必须作为reference，不重新包装为创新。

## 第一批Phase B微实验（尚未启动正式矩阵）

B01：prefill长度变化时最终S是否固定，而global cache随L变化；B02：resident与显式spill策略的state I/O差异；B03：QSA r边界前后index/tail更新；B04：recurrent/global相邻层只传activation的边界检查；B05：同B交接与缺组/错版本反例；B06：专家与state/KV同时访问共享plane、buffer和link；B07：prefill/decode TP不同的head布局交接；B08：用实际模型kernel trace核对以上字节与生命周期。

先固定逻辑流量比较layout，再固定layout改变模型primitive；不得同时改变模型大小、量化和硬件资源后声称隔离了attention类型的因果作用。
