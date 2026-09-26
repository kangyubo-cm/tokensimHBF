# 现有tokensimHBF审计与分层边界

## 简短审计

已核对仓库README、已批准实验方案、design-review、choosing-a-simulator与纠误档案，并检查当前源码。发布文档中的277测试/24模型是2026-09-24快照口径，不当作此后研究代码的当前全量验收。

| 层面 | 当前已有能力与入口 | 本问题仍缺什么 |
| --- | --- | --- |
| 服务层 | `tokensim-hbf/TokenSim/llm/llm_engine.py`、`llm_scheduler.py`：request、prefill/decode、连续批处理、分页状态、TP/DP等 | 不应搬到hbf_micro |
| 模型与算子 | `config/model_config.py`、`latency/operator_table.py`及specialized backends：逐层mixer/FFN、MLA/GDN/KDA/稀疏模型、dtype及分析/查表来源 | Kimi Linear≠Kimi K3，Qwen3.5≠Qwen3.8；后两者需checkpoint绑定及独立流量适配，不能换名称复用旧profile |
| 状态与放置 | `hardware/{campaign_memory,hybrid_moe_memory,sparse_moe_memory,prefix_state}.py`：有限缓存、权重/KV/state、恢复、tile和物理字节计数 | 语义请求尚未作为稳定的MemoryOp边界；部分model-side路径已携带stack/plane选择，不能直接作为新模型接口 |
| 介质近似 | `hardware/memory_fabric.py`：按plane排队、读写非对称、页对齐、有限staging、共享路径 | 主要以`planes_per_stack`展开，缺独立die/block状态、真正NAND page/cache register生命周期、erase、GC与wear |
| GC声明 | `campaign_memory.py`明确要求`gc_status=not_modeled`及额外乘数1.0 | 这是能力边界，不是“没有GC开销”；固定WAF乘数不能支撑寿命和reclamation研究 |
| 结果 | `research/hbf_campaign`有流式记录、身份和结果检查 | 不能用A6000/Qwen3-8B误差证明HBF器件或新模型准确；不能把旧被拒绝版本当上游原版缺陷 |

此前细化的HBF研究路径可保留作服务级参考，但不再继续把完整NAND内部机制塞进tokensimHBF。

## 模块职责

```text
Kimi/Qwen结构与kernel/调度分析
              ↓ 逻辑对象、字节、依赖、状态版本
 tokensimHBF：request/batch/GPU/HBM/HBF placement/通信/overlap
              ↓ 仅发给HBF的MemoryOp（不含physical plane）
 hbf_micro：mapping → page/buffer/plane/die → TSV/base/PHY
              ↓ 完成时间、物理流量、GC/wear、资源状态
 小规模详细实验 → 条件化service model → tokensimHBF backend
```

| 模块 | 责任 |
| --- | --- |
| `interfaces.py` | 版本化逻辑操作、结果、同边界handoff合同 |
| `geometry.py` | page→block→plane→die→stack，容量与地址合法性 |
| `scheduler.py` | 按实际ready事件调度；原子取得array/peripheral资源，避免抢占未来链路 |
| `media.py` | tR/tPROG/tBERS、每plane有限page/cache寄存器、正常program、路径资源 |
| `mapping.py` | 逻辑对象/页到物理页；naive/striped，out-of-place写，逻辑失效 |
| `gc.py` | 小规模blocking greedy victim参考；有效页真实读/写后再erase |
| `wear.py` | 逐block擦除次数与含未擦除块的分布，不推测真实寿命 |
| `stats.py` | 逻辑/物理字节、RMW、GC、三种写放大口径 |
| `simulator.py` | 编译语义依赖到物理命令，执行、守恒与归因 |
| `primitives.py` | 模型流量原语fixture，不执行神经网络数值计算 |
| `topology.py` | direct / cascaded / co-located路径模板；HBM阵列及放置仍属系统层 |
| `backend.py` | 未来service model协议；目前没有伪装为已校准的查表后端 |

## 最小实现的物理取舍

- 正常NANDprogram占用page register，直到编程结束。read cache register支持array-read与前一页输出重叠。cache-program、multi-plane命令合并、ECC/read-retry未建模。
- `array_busy_domain=plane`是独立plane参考；可改为die检查保守共享约束。真实器件能否跨plane混合读/写必须由设备资料决定。
- 外围电路位置和资源并行度是两个变量。每die1条资源与base die集中2条资源，在2die情况下可保持总资源预算；不会因为换了名字就凭空提速。
- GC采用**全局阻塞、每次一个page-copy buffer、同stack搬迁**的简单参考。copy读写走内部路径，不借GPU链路免费搬运，也不让同一物理页在erase前重复program。后台GC、跨stack搬迁、wear leveling未实现。
- cache register是NAND流水寄存器，不能与FlashAccel的每plane 32KB额外SRAM、HBFlex的base-die 40MB SRAM混称一个缓冲。
- 小读支付完整物理页读取，返回链路只发送所需逻辑字节；partial write的RMW在base侧保留一个完整页，内部读/写各支付页流量，外部只输入更新字节。merge计算本身未标定，不能把时延当真机保证。
- DISCARD是语义失效，不等于立即erase。请求完成也不等于保留prefix失效；tokensimHBF必须在引用和生命周期真正结束后发DISCARD。
- 程序只做字节/时序模型，不计算KDA矩阵元素或Flash电荷状态；数值正确性与器件时序校准是后续不同验证层。

## 最小实现路线与退出条件

M0合同＋几何；M1媒体/缓冲/路径；M2映射＋真实copy/erase/WAF/wear；M3按论文实现baseline策略；M4模型checkpoint/真实kernel primitive trace；M5离线拟合service model；M6仅关键窗口详细replay。当前完成M0/M1及基础M2参考与M4的参数化流量合同，不宣称M3–M6已完成。每层先通过物理不变量，再允许对照图；不以全服务case数替代这些检查。
