# HBFidea 接手规范与完整工作上下文

更新日期：2026-09-24。最初完整学习Claude会话，之后按用户授权接续实现；当前交付与GitHub私有发布状态见第25节最终完成状态。

## 0. 当前最高要求与授权

当前实验范围与主机分工以最新第56节及manager/code/research/campaigns/hbf_p1_static_v1/STATE.md为准；旧资源上限和批次等待条件属于历史。

**用户在交接完成后明确授权 Codex 接替 Claude，完成整个模拟器任务并使用服务器；在保证质量的同时尽可能快地完成通用模拟器；2026-09-24最新目标为与真机误差尽量控制在5%以内。不要过度绑定或依赖A6000，重点参考TokenSim作者如何保证一致性与可信度。每次后续工作回合都必须翻阅本 AGENTS.md 和原 Claude session。** 原会话路径与索引见第2、16节；初次交接已从头到尾通读全会话。后续每次均须实际打开两者，并按正在处理的问题回查原始记录，不能只凭压缩摘要或记忆。

最初交接轮只授权学习与交接，没有运行模拟器验收、连接服务器或修改源码；后续用户已明确授权接续，不能再据旧授权边界停工。用户最新已授权提交、推送到其GitHub私有仓库，覆盖旧不提交/不推送限制；仍不动HBFstudy（允许只读trace），不将图片中的凭证写入文档，保持仓库private。

本文件是项目交接上下文，不是所有旧消息的无差别转录。已把用户要求、纠正、设计理由、重要实现、失败与修复、证据、最终实验数据、未完成项和接续入口集中保存在这里。完整历史代码、每次命令和原始输出仍可按第 16 节索引回到原会话。密码、私钥正文、令牌不得写入本文件。

### 文件位置

- 工作工程和本文件主副本：`/home/kyb/HBFidea/AGENTS.md`，WSL 发行版 `Ubuntu-22.04`。
- Windows 当前任务目录的完整交接副本：`D:\HBFidea\AGENTS.md`。
- 这两个 HBFidea **不是同一个目录**；`D:\HBFidea` 原来只有 `文献` 子目录，实际模拟器在 WSL。
- Windows 可通过 `\\wsl.localhost\Ubuntu-22.04\home\kyb\HBFidea` 访问实际项目。
- 本次两份 AGENTS 内容一致。后续若更新，WSL 为主副本，并同步 Windows 副本，避免两份状态分叉。

## 1. 必须准确保持的项目意图

目标是：**以 TokenSim 的 hbf 分支为修改基础，吸收原版 main 的通用能力，把作者的 HBF Sucks 论文专用版本改造成可用于用户自身科研的、可配置且可信的通用推理服务模拟器。**

核心优先级：模拟器的通用性与科研可信度；在保证质量的同时加快推进，不用反复调查、重复验证代替实质进展。

必须覆盖的维度：

1. 同一段 trace 可换模型回放；模型不能局限于作者论文中的五个或后来加入的若干目录条目。
2. Dense 与 MoE 都要兼顾；MHA/GQA/MQA/MLA、混合注意力、滑窗、GDN/KDA 等线性注意力要按实际结构区分，不能把所有模型硬套为普通 Transformer。
3. 用户可自行适配 A100/H100/B200 等现有 GPU、新的 HBF GPU 方案、多级存储、不同连接方式和拓扑。**不能只改带宽等数值而忽略结构不同。** 复杂的具体硬件系统允许留给使用时配置，不必预先枚举所有系统。
4. 除原 TokenSim 功能外，尝试提供更细的推理表征，供研究模型、算子、状态、访存、排队、通信及能耗使用。
5. 先审查现有能力，已有能力足够时不重复造轮子，不做冗余改动。保持模块边界，能够用配置表达的设计点尽量不要写成模型名/硬件名特判。
6. 修正错误要记录到 `对原tokensim和branch的纠误.md`：问题、原位置、证据、影响、修复、验证。
7. 要用真机对齐检验可信度，区分单步、端到端、吞吐、TTFT、TPOT、分位数以及能耗，不能用某一项好看的结果代替全部结果。

### 精度要求的演化，不能丢失其逻辑

- 最初用户提出“误差验收线的话大约1%？你看着办”。
- 随后明确：“尽量1%”“实在做不到就如实汇报相对误差与原因”。这是努力目标，不是允许虚构已达标。
- 运行中又追加了关键纠正：**“你不只是汇报，你更要去尽量削减这个误差尽量低于5%，我让你查原因是让你尽量削减这个误差。”**
- 最后要求继续提高可信度和真机一致性，并且“保质保量还要快”，可参考原 TokenSim 低误差的方法。
- 2026-09-23曾提出尽量3%以内。**2026-09-24最新纠正替代该目标：用户急用，尽快完成；与真机误差尽量5%以内即可，真机也有降频等变化；不要过度绑定A6000，不要过度依赖其特性，重点学习原TokenSim的一致性与可信度方法。** 不再扩展A6000专用调参循环；保留既有测量为证据，优先通用接口、正确语义和可复现验收。
- 所以不能停在解释误差，也不能把目标改成“功能多”“测试全过”“吞吐接近”就宣布结束。也不要把用户的“尽量”改写成无条件保证每项低于 1%。

### 明确边界与非目标

- 本项目是 `HBFidea`，不是 `HBFstudy` 的论文复现项目，不以强行复现论文数值、推翻作者或重新复现全部 findings 为目标。
- 用户后来明确允许读取 `/home/kyb/HBFstudy/traces` 的四条 trace；这是读数据的例外，不代表可以修改 HBFstudy。
- **不提交 commit，不向作者课题组发 PR，不推送。** 历史早期“请用户决定怎么提交”的提议已经被用户否定，不得重提为阻塞项。
- 将来若确需 GitHub，按用户要求走 Windows 侧的用户账户；这不等于已获发布/推送许可。
- 不保存或回显截图中的密码，不读取或复制私钥正文。
- 不把旧会话/Claude 自动记忆中的其他科研方向带入本项目；它们不是本项目需求。
- 原分支 `tasks.md` 已是历史参考并被删除，里面“first commit”等上游要求不覆盖用户的不提交要求。

## 2. 定位到的原会话与真实中断点

- 会话标题：`Tokensim HBF 通用模拟器改造`。
- Session ID：`5b4c5c6d-fcfa-4ca4-9d7a-c791cf26aa98`。
- 原记录：`/home/kyb/.claude/projects/-home-kyb/5b4c5c6d-fcfa-4ca4-9d7a-c791cf26aa98.jsonl`。
- 原始记录 3,615 条，9,983,645 字节；包括 602 个 user 类型记录、1,378 个 assistant 类型记录，另有附件、队列消息、快照、压缩及错误记录。user 类型中大多数是工具返回，不能只筛 user 文本就认为读完。
- 起止：2026-09-23 03:31:55 UTC 至 12:38:27 UTC，即北京时间 11:31:55 至 20:38:27。
- 中间发生过额度限制、网络错误和一次自动上下文压缩；这些不是任务完成。
- 真正最后错误：`401 OAuth access token has been revoked`，随后 `Your account is on hold and can't use Claude Code`。
- **最后成功操作不是完成校准，而是 ragged vs uniform decode-attention 微基准。** 它在相同平均上下文下比较不同请求长度的混合批次，结果刚返回，尚未转化为模拟器改动或最终判断，账户即被停用。

## 3. 工程位置、环境与 Git 状态

| 路径 | 用途与边界 |
| --- | --- |
| `/home/kyb/HBFidea/tokensim-hbf` | 实际修改工程，本地分支 `hbf-generic` |
| `/home/kyb/HBFidea/tokensim-main` | main 对照克隆，保持干净 |
| `/home/kyb/HBFidea/.venv` | 本地模拟 Python 3.12 环境；不是远端 vLLM 环境 |
| `/home/kyb/HBFidea/validation` | 原版基准、差分脚本、能力矩阵 |
| `/home/kyb/HBFidea/validation/realhw` | 真机回放、采集、比较、校准、诊断及所有本地原始结果 |
| `/home/kyb/HBFidea/datasets` | ShareGPT、Azure CSV、tokenizer |
| `/home/kyb/HBFidea/tools/aiconfigurator` | 固定版本的采集工具参考克隆 |
| `/home/kyb/HBFstudy/traces` | 经授权只读的四条 Qwen trace |

上游仓库是 `https://github.com/pku-lemonade/TokenSim`。

- hbf 原始提交：`0b8d75184f404ab95b69dc0e003ad5623946db0d`，2026-09-01 的孤立快照。
- main 对照提交：`a94554a0bc10053da4d6306008fee3d982280f1c`，2026-09-20。
- 内容层面的共同基础：`967692faf63a5d360dc5de0ed15bac92609e781b`，2026-08-22。
- Claude 曾临时 graft hbf 到该基础，再 `merge --no-commit` main；临时 replace 引用后来已删除。
- **本次本地核对**：hbf 工作分支仍为 `hbf-generic`，HEAD 仍是原始 hbf 提交，`MERGE_HEAD` 仍为 main 提交；459 条 Git 状态条目、没有未解决合并冲突。混有暂存、未暂存及新文件，不可声称“最终所有改动都已暂存”。
- main 克隆状态条目为 0，HEAD 为上述 main 提交。
- pending merge 是未提交的开发状态，不是需要替用户完成的维护任务；不要 `merge --abort`、`reset --hard` 或清理工作树。
- 本地 simpy 4.0.2 需要 `setuptools<81` 的 `pkg_resources`；使用已有 `.venv/bin/python`。历史 `pytest` 不存在，项目实际跑 `unittest`，无需为交接重装环境。

## 4. 总体架构与为何选择这条改造路线

hbf 的通用部分来自 main 的旧版本，HBF 增量集中在 Mooncake offload 与固定显存预设。main 后续已有带来源分级的模型/设备/拓扑目录、AIConfigurator 实测算子表、分块 prefill 等。因此选择把 main 的能力合入 hbf，而不是在旧 roofline 上重新实现一遍。

目前主流程：

`workload record → Request → 到达/派发 → paged scheduler + KV/state allocator + connector → per-step operator composition → table lookup / analytical fallback + communication → 请求/步级/能耗结果`。

- 工作负载格式包括 synthetic、JSON pairs、Qwen JSONL。带 timestamp 时按时间重放；`--qps` 不能覆盖已记录时间，缩放用 trace 专用参数或预生成计划。
- paged-attn 的 `max_parallem_sum` 是并发请求上限，兼容拼写需保留；`max_num_batched_tokens` 是步级 token budget。
- 调度使用 `num_computed_tokens`、`scheduled_tokens`，一批可包含 decode 与 prefill chunk；完成 context 的一步才产首 token。
- 主延迟后端 `operator_table`：精确匹配 → 同离散键内插值 → 有界外推 → 分析式回退。`table_first/table_only/analytical_only` 明确来源；缺失形状导出，不能隐藏分析式占比。
- GEMM 的 `(m,n,k)`、注意力头数等按 TP 本地维度生成；PP 按本段实际层；MoE 有专家位置、路由分布、不平衡、通信。
- `--operator_backend` 指 vLLM/TRT-LLM/SGLang 等数据来源；当前代码优先 vLLM。某些旧文档仍写 TRT-LLM 优先，不能照抄。
- `--latency_backend analytical` 是单独的分析式估算路线，不等于同硬件实测模型。
- Mooncake 的通用 store/connector 在 main 也存在，HBF 卸载层依赖它，因此保留。删除的是论文专用脚本、固定预设和私有 gitlink，而不是整个 Mooncake。

## 5. 模型通用化：已经实现的结构与必须承认的限度

### 5.1 目录和描述形式

`data/models/*.yaml` 是架构信息入口；`data/psla/*.json` 主要放负载默认值及 SLO。论文模型的旧 PSLA 架构覆盖已去掉，以免修正 YAML 后又被旧参数覆盖。旧接口仍可能允许覆盖，不能宣称已彻底消除所有覆盖路径。

`scripts/hf_config_to_model_yaml.py` 从 HF config 提取架构，支持：

- `head_dim`、GQA/MQA、MLA 各低秩/头宽参数、模型/激活/KV dtype。
- dense/MoE、共享专家、top-k、显式 `moe_layers`、稀疏层间隔。
- `layer_types`、`full_attention_interval`、`sliding_window_pattern`。
- Kimi 的 `linear_attn_config`（注意层号从 1 开始）。
- MiniMax 的 `attn_type_list`。
- Nemotron-H 的 `hybrid_override_pattern`：M 为仅 Mamba、* 为仅 attention、- 为仅 dense FFN、E 为仅 MoE FFN。
- Qwen3.5 全 MoE 没有 dense intermediate_size 时回退专家宽度；Gemma 未显式给 tie_word_embeddings 时按其绑定嵌入默认处理。
- 后来补充 `qk_norm` 和 Qwen3/Gemma3/OLMo 等家族识别；相应目录条目已改。

不能把“能够转写 config”说成“任意新模型已经精确支持”。转换脚本中的简化、缺少的算子、混合精度与特殊层仍需核验。

### 5.2 每层两个独立维度

- token mixer：`full_attention / sliding_attention / linear_attention / none`。
- FFN：`dense / moe / none`。
- 原始显式配置与推导后的 `_mixers/_ffns` 分离，避免 `dataclasses.replace` 带入已推导的旧布局。
- 线性层 `LinearAttentionSpec.kind`：`gdn / kda / mamba2 / lightning / generic`，具有 key/value heads、头宽、卷积、状态 dtype、chunk_size、可选投影宽度等。
- 不把 GDN/KDA 的固定递推状态等同于随上下文增长的 softmax KV。两者 prefill 算法及 decode 工作量也不同。

### 5.3 存储记账

- GQA：每 token、每 attention 层存 K 与 V；按真实 KV heads、head_dim、KV dtype、PP 层数计算，TP 按 KV heads 分片或复制。
- MLA：每 token 每层存一个 `kv_lora_rank + qk_rope_head_dim` 潜向量，各 TP rank 保持完整潜状态副本；不能直接按 TP 除掉它。
- 线性层：每请求固定 recurrent state `num_v_heads × d_k × d_v × state_dtype_bytes`，另加短卷积状态；按 value heads 做 TP 本地记账。
- full-attention 层增加逐 token KV；滑窗层在窗口附近封顶，当前按请求预留；线性/滑窗固定份额在 BlockManager 中按数量扣除，避免创建海量 block 对象。
- 纯线性阶段使用最小非零记账单位维持 allocator 接口，这是一种实现近似，不是真有普通 KV。
- 默认关闭含线性层模型的 prefix reuse，因为 KV block 命中不能恢复递推状态。打开 `linear_attention.prefix_caching` 不代表已验证实际服务框架有正确状态快照能力。

### 5.4 目录中代表性模型

本次核对 `data/models` 有 **24 个顶层 YAML**。旧汇报的“17 个”是过时/不完整计数。

| 模型 | 重要结构 | 会话中核算出的典型量 |
| --- | --- | --- |
| Qwen3-4B/8B/32B | dense GQA，head_dim 128 | KV 全模型 144/144/256 KiB 每 token；8B 为 36 层、8.190B 参数 |
| Llama-3.1-405B | GQA | 504 KiB 每 token；约 405.8B 参数 |
| DeepSeek-V3.2 | MLA + MoE | 68.6 KiB 每 token；约 671.0B 参数（旧 685B 标签不作为真实结构依据） |
| GLM-5.2 | MLA + MoE | 87.8 KiB 每 token；约 743.2B 参数 |
| Kimi-K2.7 | MLA + MoE | 68.6 KiB 每 token；约 1026B 参数；混合权重量化仍简化 |
| MiniMax-M2.7 | GQA + MoE | 248 KiB 每 token；约 228.7B 参数 |
| Qwen3-Next-80B-A3B | 12 full + 36 GDN，48 MoE FFN | 24 KiB 每 token + 73.7 MiB 每请求线性状态（未 TP 分片） |
| Qwen3.5-35B-A3B | 10 full + 30 GDN，40 MoE FFN | 20 KiB 每 token + 61.4 MiB 每请求状态 |
| Kimi-Linear-48B-A3B | 7 MLA + 20 KDA，1 dense + 26 MoE FFN | 7.9 KiB 每 token + 41.4 MiB 每请求状态 |
| GPT-OSS-20B | 12 full + 12 sliding，24 MoE FFN | 全 attention 层未窗口封顶前 48 KiB 每 token |
| Gemma-3-12B | 8 full + 40 sliding，48 dense FFN | 文本骨干约 11.765B，视觉部分不计 |
| Nemotron-Nano-9B-v2 | 4 full + 27 Mamba + 25 无 mixer；25 dense FFN | 16 KiB 每 token + 136.9 MiB 每请求状态 |
| MiniMax-M1-40k | 10 full + 70 lightning，80 MoE FFN | 约 456.1B，40 KiB 每 token + 280 MiB 每请求状态 |

上述模型主要通过结构、参数量、KV/state 公式测试和若干模拟冒烟；**当前完整真机端到端验证仍集中于 Qwen3-8B + A6000，不代表这些混合模型均已真机校准。**

### 5.5 仍有近似的模型功能

- 线性核心使用分析式工作量/效率，GDN、KDA、Mamba2 的各自 kernel 行为不能因为共用几何接口就视为已同等精确。
- DSA/indexer、MTP/投机、多模态/视觉编码器未完整建模。
- 单一权重 dtype 简化 Kimi、GPT-OSS 等实际混合精度模块；元数据能表达 dtype 不等于全部模块精度准确。
- MLA prefill 解压、吸收式 decode 投影也存在代理估算。
- per-layer 结构与 kernel profile 之间还需对具体模型补采；不要将“参数量在 3% 内”当成推理延迟在 3% 内。

## 6. 硬件系统能力

### 6.1 派生设备

- YAML `base_device` 或 cluster worker group 的 `hardware_overrides`。
- 可改容量、带宽、计算能力、互连、分析式参数、reserve 等；身份/别名不盲目继承。
- 裸数覆盖自动标记 `source_id: override`、grade D，不能继承原设备官方规格的证据等级。
- 无自有实测表的派生设备寻找最近有算子包的祖先；按 `analytical(target)/analytical(source)` 缩放表延迟。源设备上完成查表及外推再缩放。
- 互连签名改变时不能继续套用祖先集合通信实测表。
- 这种缩放是带假设的推演，不是“新 HBF 显卡的实测结果”。只改容量的单步成本不变，容量约束/排队仍可能改变端到端表现。

### 6.2 多级存储及接入

- `memory` 为 primary；`memory_tiers` 描述额外 HBF/DRAM/CXL 等层。
- `placement.weights`、`placement.kv_cache` 指定所在层；激活当前留 primary。
- `attach.link/links/shared_by` 与 `access_latency_us` 描述接入链路、并行链路、共享数及访问延迟。
- 当前有效带宽是 `min(media_bw, link_bw × links) / shared_by`，容量为 `capacity / shared_by`。
- 分析式按 weight/KV/activation 各类字节的所在层求成本。静态均分、串加访问成本属于近似，不是动态资源竞争模拟。
- main 原有层级拓扑/fabric：switched、all_to_all、ring、fat_tree、bus；集合通信 auto/ring/tree/direct；支持 rank/device_indices、TP/PP/DP/EP 映射。
- **尚不能宣称已覆盖任意互连图、动态共享争用、链路队列或所有异构执行结构。** 原有通信仍主要是单步内无争用服务时间估算。

### 6.3 HBF 卸载与设备内 HBF 是不同层面

Mooncake Store 的 HBF tier 模拟 KV 卸载，具有顺序/4KiB 随机读写带宽、读写延迟、容量、LRU、计数器。4KiB 到 10MiB 中间按对数插值，随机默认 0.8 倍顺序带宽。

设备 `memory_tiers + placement` 描述张量驻留的硬件存储。二者不能混为同一个机制，也不能重复收费。

`scripts/hbf/make_configs.py` 把 H100/B200 的六组论文 HBF1/HBF1-48GiB/HBF2 作为可覆盖的起点，生成 cluster/HBF/容量匹配 SSD 配置。它们不是固定核心逻辑或真实量产硬件。旧 connector 的 `accelerator_memory_preset/hbf_preset/target_hardware` 已移除并报迁移提示。

## 7. 实现文件索引

下列相对路径均相对 `/home/kyb/HBFidea/tokensim-hbf`。

| 文件/目录 | 责任 |
| --- | --- |
| `TokenSim/config/model_config.py`、`layers.py` | 模型维度、MLA、逐层 mixer/FFN、线性状态、参数量、qk_norm |
| `TokenSim/config/cache_config.py` | 每 rank 权重、full KV、滑窗/线性状态、tier 容量、PP 层范围 |
| `TokenSim/block/block_manager.py`、`kv_cache_manager.py` | 物理块、共享前缀、引用/释放、每请求 state 数量 |
| `TokenSim/config/serving.py` | 服务外部开销配置 |
| `TokenSim/llm/llm_scheduler.py`、`llm_engine.py`、`llm_request.py` | 调度、异步准入近似、执行/迁移、请求计时、step log |
| `TokenSim/hardware/device/{spec,catalog,derive}.py` | 设备规格、派生、tier、功率、来源 |
| `TokenSim/hardware/{context,placement,topology,links}.py` | 数据加载、表来源设备、拓扑放置与链路 |
| `TokenSim/latency/operator_table.py` | 步级算子合成、ragged、CUDA graph padding、融合norm、mixed table、统计 |
| `TokenSim/operator_data/{schema,workload,lookup,package,generator}.py` | 表键类型、FLOPs/字节、插值/外推、包验证/合并 |
| `TokenSim/operator_data/analytical` | GPU/Groq/通用回退模型；不是实测数据 |
| `TokenSim/moe`、`TokenSim/comm`、`TokenSim/parallel.py` | MoE 层/专家/路由、不平衡、并行通信 |
| `TokenSim/mooncake`、`TokenSim/kv_transfer/connectors` | HBF/SSD store 与 transfer 状态 |
| `TokenSim/config/psla_config.py`、`util/results.py` | 结果字段、请求/步骤/流量/能耗导出 |
| `benchmark.py` | CLI、加载、运行、导出入口 |
| `scripts/hf_config_to_model_yaml.py` | HF config 转换 |
| `scripts/collect/common.py`、`collect_elementwise.py` | graph/launch 计时、融合逐元素算子采集 |
| `scripts/collect/collect_mixed_attention.py` | 实测混合批次中 decode 行的额外 attention 成本 |
| `scripts/collect/merge_repeated_gemm.py` | 多轮采样 min/median 选择及限制 m 范围 |
| `tests/test_derived_devices.py`、`test_mla_models.py`、`test_hybrid_models.py` | 新模型/硬件结构测试 |
| `tests/test_decode_attention_grouping.py`、`test_serving_overheads.py` | 分组、延迟、CUDA graph、能耗测试 |

## 8. 纠误的来龙去脉与不能复活的错误判断

原 `对原tokensim和branch的纠误.md` 已写 H1–H13、M1–M5，但文档只覆盖较早阶段。

| 发现 | 影响与处理 |
| --- | --- |
| hbf 用 hidden/heads 代替显式 head_dim | Qwen3-32B KV 160→256 KiB，4B 90→144，MiniMax 124→248；按真实维度修正 |
| MLA 被当 MHA/GQA | DeepSeek KV 1708→68.6 KiB（约24.9倍）；GLM 384→87.8（4.38倍） |
| HF config、PSLA、roofline 参数互相矛盾 | GLM 旧72头/9216/96层，config为64/6144/78；Qwen32 FFN27648应25600；DS专家宽3136应2048 |
| 稠密权重公式12LD²与固定vocab；MoE少算SwiGLU矩阵；全部bf16 | Qwen32估20.4B实际32.8B；MiniMax152.3B实际228.7B；DS权重旧约1367.7GB而主导FP8约671GB；采用架构/精度记账 |
| 硬件单一TFLOPS口径混用 | H100近BF16值，H200/B200用了FP8值，H100容量写96；采用per-dtype目录 |
| 显存预设写死且由connector反向改硬件 | 改为派生设备配置，旧预设字段拒绝并说明迁移 |
| HBF全prompt命中跳过末块重算，SSD不跳 | 去tier特判，保持同一参考语义 |
| HBF命中token计到DRAM | 使用offload-tier分类 |
| HBF保存忽略async/overlap | 去tier特判，让配置控制 |
| HBF1200GB/s后面串50GB/s RDMA | 明确是建模选择，新增offload_protocol；没有因此宣称已还原真实本地HBF数据通路 |
| 原通用全局系数pre*1.41+9ms、decode/0.55 | 不能跨硬件当真值；改用实测表/可标注回退 |
| MoE示例被换成1TiB DIY A100 | 恢复main示例；删除论文扫描、粗化hash、私有gitlink等 |
| hbf忽略docs/dataset | 恢复通用文档和fixture |
| main按128token桶求和attention | 各桶重复kernel成本；新增ragged，最终改为真实平均context而不再向上取128 |
| vLLM fp8_block GEMM很慢 | 原表B200约180µs/H100约60µs；后来读到采集器对fp8_block明确关闭CUDA graph，说明测量路径可能解释差异；不能只凭跨框架数值说数据造假 |
| elementwise表缺失/后来采集计时不一致 | A6000后来补采；单次launch约15µs地板改graph后小kernel约1–4µs |
| residual_add行实际上是fused_add_rms_norm | 正名add_rmsnorm并修正合成，避免另算norm重复收费；有融合表时启用 |
| Qwen3 Q/K norm遗漏 | 增加qk_norm与目录/转换识别；其他结构准确性仍需单独确认 |
| FA2混合批次不是decode-only成本 | in-engine kernel trace证实GQA packing变化；新增实测mixed_decode_attention表 |
| GEMM长时间采样漂移 | 重采多轮、保留原始pass；最后按m范围选择数据，见第11节；这是局部经验证的选择，不是所有GPU通则 |

**已被排除的错误：** `_own_plans` 虽只列部分 tier，原计划已有 `extra.connector`，并不会因此漏掉 HBF；Claude 核实后没把它列入纠误。后续不得重复当作新 bug。

## 9. Claude阶段的历史验证（Codex最终验证见第18节）

1. 初始 hbf 137 个测试、main 198 个测试通过。
2. 合并/泛化后历史完整测试逐步为 223、226、229、241、245、247；最后可定位的完整 `unittest` 结果是 **247 通过**（原会话 L3021）。后来还有新增测试和代码/表修改，不能说当前最后状态已经完整重测通过。
3. 历史多次 main 对齐 8/8，比较已有字段、排除墙钟和随机 engine UUID、允许新增结果字段。最后阶段的所有改动之后尚无新的完整对齐验收输出。
4. 八个主对照用例：synthetic A100 Llama7B、JSON pairs、MoE toy TP2/DP4、Mooncake SSD reuse、Qwen JSONL prefix、traceA Llama3-70B H100 TP8、B200 analytical、Mixtral H100 EP8。
5. hbf 原版对照的两个 traceA300/Qwen32/HBF与SSD场景：store hits284、puts294、writes44205、prefix hit约0.2881一致，字节恰好×1.6。**这两例HBF读取字节为0，不能用它们证明HBF读路径准确。** 旧 README synthetic 第三例一度缺少新结果，不能把“全部三例都验收”从概述中脑补出来。
6. 模型参数/KV/state公式、容量边界、带宽敏感性、混合模型步级/端到端模拟冒烟已做；这些是结构验证，不是全模型实测精度。
7. 本次 Codex 只读取既有结果，没有把历史测试当作自己新跑的测试。

## 10. 真机资源与实验协议

### 10.1 远端配置与使用规则（2026-09-23实际使用）

- 地址 `39.104.72.129`，端口 `13222`，用户 `kyb`，主机名 `node04`。
- 专用密钥路径 `/home/kyb/.ssh/hbfidea_server_ed25519`，不记录私钥内容。
- 历史添加 `hbfsrv` alias 的尝试被拒绝，因此使用显式 SSH 参数，不假设 alias 已存在。
- 单张 NVIDIA RTX A6000，48GB GDDR6，SM86/84SM，显存实测 `50,897,289,216` 字节，L2 6MiB，规格带宽768GB/s，300W。共享服务器，不动其他用户任务。
- NVML内核580.173.02与系统用户库580.178.04不匹配；CUDA能用但vLLM设备识别失败。已提取匹配NVML到 `/mnt/n0n1/kyb/nvidia580173/lib`，仅本项目进程设置 LD_LIBRARY_PATH，**未重装系统驱动，未重启服务器**。
- 远端环境 `/mnt/n0n1/kyb/envs/vllm024`：vLLM0.24.0、torch2.11.0+cu130。系统nvcc12.8导致FlashInfer sampler JIT路径有问题，实验设 `VLLM_USE_FLASHINFER_SAMPLER=0`。
- 原会话 L1003 的师兄图片明确说：**服务器可能随时被收回，之后可能换机，会提前通知用户；要下载大型权重或数据集，应放 `/mnt/n0n1/kyb`。** 对当前服务器只作获授权使用，不假设机器长期固定；使用前核实当前资源，避免侵扰其他用户。
- 大文件均在 `/mnt/n0n1/kyb`，下面有 `models`、`envs`、`cache`、`work/{tokensim,realhw,aiconfigurator}`、`runs/qwen3-8b`、`collect/rtx_a6000`、`logs`。
- 优先服务器；本机后备是 RTX4060 Laptop 8GB，不是旧文档提到的4090。服务器可能被师兄收回/更换，未来开新实验前核对可用性。
- AIConfigurator固定提交 `f254959eb89e2f206b8f9a77051644d7c1cbdb89`。远端GitHub访问不通，工具曾本地克隆后同步。

### 10.2 数据及计划

四条原始Qwen匿名生产trace：

| trace | 请求数 | 时长约 | 平均输入/输出token |
| --- | ---: | ---: | ---: |
| traceA | 43058 | 7199秒 | 2331 / 430 |
| traceB | 172800 | 7200秒 | 915 / 92 |
| thinking | 10812 | 7192秒 | 4763 / 3651 |
| coder | 43011 | 7199秒 | 5748 / 808 |

原速对单卡A6000过重，故从约第600秒截取窗口并拉伸时间，不冒充完整2小时原速实验。`make_plan.py`保留输入/输出长度、hash、相对时间，过滤超过maxlen32768/maxoutput8192等请求并报告丢弃数。thinking计划丢16条、coder丢2条（按原生成参数）。

公开补充数据：ShareGPT_V3_unfiltered_cleaned_split（94,145段对话，约672.8MB）和 AzureLLMInferenceTrace_conv/code（2023，分别19,365/8,818数据行）。ShareGPT取首轮问答、Qwen3 tokenizer、常用长度过滤及固定种子泊松到达；计划保存的是长度与唯一hash，不是原文本语义推理。Azure沿用记录的时间/长度再截取缩放。两者未提供真实prefix reuse，计划按唯一hash处理，不能把无复用设定写成真实业务绝无复用。

### 10.3 两端对齐设置

- Qwen3-8B、BF16、TP1；block16、prefix cache开启、chunked prefill budget8192、maxseq256、maxmodel32768、gpu utilization0.90、seed0。
- prompt token由block hash确定性生成，同hash前缀生成相同token前缀；强制 `min_tokens=max_tokens=output_length`、ignore_eos、temperature0。
- 模拟器与真机读取同一计划；单卡回放/采集不能同时跑，避免测量干扰。CPU侧模拟可并行（evaluate.py已有--jobs）。
- 基准vLLM日志显示KV容量189,536token/11,846块；cluster `data/clusters/1_a6000/vllm024_qwen3_8b.json`用reserve `6,567,034,880`字节对齐，标C。这是该模型/软件配置的校准，不是A6000通用reserve。
- TTFT为首token到达延迟；TPOT为后续平均token间隔；E2E为请求完成时间。服务端与客户端口径不同，必须注明。
- 原replay只保留首/末token汇总，没有每token时间戳；不能假装已能重建完整inter-token分布。
- vLLM `/metrics` 包含warmup请求（常出现N+1），求和/计数比较时注意；prefix_queries在压力/重试下不是简单prompt总数。

### 10.4 回放完成情况

10组共3,750个计划请求；3,749成功。traceB有1个`ServerDisconnectedError`，其余成功请求输出长度精确匹配。traceB模拟仍施加800请求负载，指标比较匹配799成功请求；不能抹掉这个差别。该轮traceB缺少收尾metrics，早期脚本错误已修，但并未补跑成功。

部分早期实验没有power.csv；后续加入200ms功率/时钟采样。不能把power参数的单卡验证扩大成完整七部件系统能耗模型。

## 11. 最终算子包、单步证据与数据选择

当前包：`data/operator_data/rtx_a6000/vllm`。

本次读取metadata确认：

| 表 | 最终行数 |
| --- | ---: |
| gemm | 12421 |
| context_attention | 697 |
| generation_attention | 1037 |
| mixed_decode_attention | 318 |
| elementwise | 84 |

dataset_version：`aiconfigurator-vllm-0.24.0+rtx_a6000-gemm-min3-m256+elementwise-cudagraph+mixed-attention-2026-09-23`。metadata中的 `calibration: {}`。

采集经历及复用要点：

- 原全网格35,742个GEMM用例耗时2小时多仍未结束，有45个失败。改为目标模型五类投影形状，不要再无理由重跑全网格。
- 五组(n,k)：(6144,4096)、(4096,4096)、(24576,4096)、(4096,12288)、(151936,4096)。
- 自定义model-case文件只有进入工具副本`collector/cases/models`才影响生成器；独立checkpoint避免旧失败阻止resume。
- pandas缺失只影响CSV转parquet，370个用例数据当时已测完；不要因尾部脚本“DONE”就忽略前面异常，也不要当数据全部丢失。
- 元素表最初56行按launch计时且残差/norm语义错误；后重采84行graph/launch对照，graph版本合入。
- mixed_decode_attention是 `time(B decode + S prefill)-time(S prefill)`；针对当前FA2后端，缺表后端仍回原估算。不是每个后端都有同样惩罚。
- 新表键decode_batch/prefill_tokens已登记整数；曾被序列化为字符串的问题已修。
- GEMM重采三遍，其中前两遍498shape完整，第三遍346shape后OOM；**并非每行都有三次有效测量**。标签min-of-3表示提供三个pass文件。
- 一度合入全部shape median，导致大m prefill比实测快约9%；因此回到backup，再仅替换 `m≤256` 的285行，取可用pass的min，较大m保留原持续负载测量。最终不是median版，也不是m≤512版。
- 采样波动中位约5.6%、p90约8.3%、最大25.8%。上述阈值/min策略是Claude在这台卡和步级结果上作的选择，有原始数据支持比较，但还不是独立证明的通用功率规律；以后不可无条件复制到所有GPU或以挑最小值“保证低误差”。

单步真值在 `validation/realhw/runs/qwen3-8b/step_bench/steps.jsonl`，3,218调度步、39类形状；另有11组kernel profile。异步调度下对齐间隔使用offset1；mixed样本需筛到注入prompt对应的一步，排除背景decode的初始prefill。

本次读取 `validation/realhw/sim/step_bench_report.json` 确认最终数值：

| 类型 | 形状数 | 平均绝对相对误差 | 最大绝对相对误差 |
| --- | ---: | ---: | ---: |
| decode | 23 | 2.64% | 7.85% |
| packed prefill | 4 | 3.45% | 4.29% |
| mixed | 12 | 2.36% | 6.24% |

这些是特定受控批形状的单步指标，不能替代端到端请求验收。

## 12. Claude中断时的历史端到端结果：t3-tables

Claude中断快照：`/home/kyb/HBFidea/validation/realhw/sim/t3-tables/summary.json`。Codex后续进度见第18节。本次直接读取核对，和会话末尾L3577一致。

参数：已有vLLM容量/功率对齐cluster，`--admission_lag_steps 1 --cuda_graph_sizes vllm --decode_attention_grouping ragged`，最终A6000算子包。**没有已完成的最终ShareGPT常数拟合报告。** 当前只有 `h1.json` 与 `vllm024_qwen3_8b.json`，未见calibrated cluster，`sim/calibration`无结果。

表内均为 `(sim-real)/real` 的有符号相对误差；TTFT/TPOT/E2E使用各组均值。

| 计划 | 匹配请求 | TTFT | TPOT | E2E | 输出吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: |
| azure_code_s600_n300_x4 | 300 | -3.76% | -0.89% | -1.25% | -0.35% |
| azure_conv_s600_n400_x1 | 400 | +1.10% | -3.42% | -2.40% | +0.93% |
| azure_conv_s600_n400_x2 | 400 | -4.69% | -0.08% | -0.25% | -0.41% |
| coder_s600_n300_x12 | 300 | +28.42% | +2.08% | +2.44% | -1.94% |
| sharegpt_n300_r10 | 300 | -10.12% | +1.52% | +0.94% | -0.73% |
| sharegpt_n300_r4 | 300 | -11.32% | +1.65% | +1.51% | -0.19% |
| thinking_s600_n150_x4 | 150 | +88.09% | +9.56% | +13.25% | -1.84% |
| traceA_s600_n400_x4 | 400 | -7.18% | -10.54% | -10.35% | +1.47% |
| traceA_s600_n400_x8 | 400 | -4.42% | +6.23% | +5.45% | -0.09% |
| traceB_s600_n800_x8 | 799 | -5.92% | -9.02% | -1.10% | -0.06% |

因此：吞吐十组绝对误差均低于2%，Azure三组均值指标较好；但thinking/coder TTFT、部分Qwen TPOT仍明显不合格。**不能宣布整体达到1%或5%。** p50/p90/p99、逐请求MAPE也已存储，应一并报告，不用均值掩盖尾部误差。

能耗历史初步结果：采用traceA×8的idle116.4W、active288.6W，校准组自身+0.31%；Ax4 -1.30%、traceB +1.08%、coder +1.71%。这些来自较早分析式模拟，不能自动当t3或所有平台最终能耗精度；接近功率墙时能耗接近主要由makespan推动。

### 12.1 中断前待解释的信号

- coder真机记录23次抢占，模拟t2记录0次；thinking真机1次，模拟t2约3次。需要继续排查容量、准入、分块分配与重算语义；不能只根据现象断言一个根因已证实。
- traceA x4 真机6633步，t3模拟6867；x8真机24099，模拟22919。误差随负载方向相反。
- x4 cached tokens：真机129136、模拟132928（25个请求不一致）；x8：129936 vs138720（11个不一致）；traceB：142608 vs146096（18个不一致）。并非完全一致；Claude判断它不是主要原因属于诊断判断，不能写成严格排除。
- 最后检查功率/SM：Ax8约288.6W/1706MHz、Ax4约288.1W/1670MHz、traceB284.5W/1649MHz、thinking290.2W/1706MHz。Claude认为这些不足以解释剩余负载相关误差，转向context异质性。

### 12.2 最后一项成功实验，尚未接入模型

`ragged_test.py`调用已存在的AttentionHarness比较相同平均context下的异质批次与等长批次：

| B | context范围 | ragged/uniform耗时比 |
| ---: | --- | ---: |
| 8 | 256–8192 | 0.998 |
| 8 | 128–16384 | 1.013 |
| 32 | 256–8192 | 1.024 |
| 32 | 128–16384 | 1.077 |
| 64 | 256–8192 | 1.066 |
| 64 | 128–16384 | 1.106 |
| 128 | 256–8192 | 1.043 |
| 128 | 128–16384 | 1.053 |

这表明“只用平均context”可能漏掉一部分batch异质性成本，最大观察约+10.6%，但只覆盖8个受控点。**不能把10.6%当全模型修正系数，也不能说它已解释thinking +88% TTFT。** 结果返回后Claude立即被封，未看到后续修改、复验或总结。

## 13. 可复用实验工具与恢复入口

以下路径相对 `/home/kyb/HBFidea/validation/realhw`。

| 工具/目录 | 作用 |
| --- | --- |
| `make_plan.py` | Qwen窗口截取、过滤、时间拉伸 |
| `make_public_plans.py` | ShareGPT/Azure计划 |
| `replay_vllm.py` | 同hash token生成、流式请求、每请求真机记录 |
| `run_real.sh`、`run_all_real.sh`、`pipeline.sh` | 真机服务、串行回放、采样与采集安排；旧pipeline并非当前自动重跑指令 |
| `run_sim.py`、`evaluate.py` | 同计划模拟；evaluate支持--jobs及--reuse |
| `compare_real_sim.py` | 匹配请求与均值/分位/逐请求误差 |
| `calibrate.py` | ShareGPT双负载拟合step overhead及output基础/并发斜率；Codex已完成一轮，结果见第18节 |
| `energy_compare.py` | 功率采样积分与模拟能耗 |
| `step_bench.py`、`step_bench_report.py` | 控制批形状真机调度步及成本模型对比 |
| `step_profile.py`、`kernel_breakdown.py` | kernel trace与分项诊断 |
| `plans` | 所有双方共用计划 |
| `runs/qwen3-8b` | 真机JSONL、metrics、功率、版本及profile |
| `collected/rtx_a6000` | 原始采样、graph/launch对照、mixed、GEMM各pass |
| `sim/t3-tables` | Claude中断快照；Codex统一验证为 `sim/final_20260924` |
| `sim/step_bench_report.json` | 最后单步比较 |

基准目录 `../golden/main`、`../golden/hbf` 是原版证据，不覆盖。改动输入后不得用 `--reuse` 旧结果冒充新验证。每次结果写独立variant，并保留参数、软件版本、数据来源及失败请求。

### 历史故障经验，避免再浪费时间

- 下载：pip/uv部分大文件曾极慢，四镜像curl+wheelhouse解决；HF镜像对Python默认UA可能403。已有依赖不要无故重装。
- 采集：只采目标shape，记录GPU独占/锁频条件；本服务器无锁频权限，测量要保留功率与时钟。
- 三遍GEMM重测两次OOM，第二次是graph pool累积，第三遍不完整。不要因有三个文件就说所有shape“三次都成功”。
- SSH曾出现≤1400B输出正常、2000B输出卡住，疑似路径MTU问题；最后gzip+base64 1200B分块取回且内容校验相符。它是历史网络现象，未来先看当前连接，别默认仍存在。
- `pkill -f`两次匹配自己shell；不要复用宽泛杀进程命令。需要清理时只针对本任务明确PID/输出路径。
- 远端临时脚本和本地 `scratchpad` 里有探针及备份；不能依赖临时目录永不消失，重要结果已有本地collected/JSONL。

## 14. 当前交付与后续边界

用户已经授权接续工作和服务器；2026-09-24明确优先尽快交付通用模拟器、尽量5%以内，不要过度绑定/依赖A6000。

1. 通用模型、硬件/拓扑、多级存储、细粒度输出已在现有实现上收尾。默认路径不包含Codex的A6000专用预测器；原实验保存在validation内。
2. 已完成251项模拟器测试、7项验证工具测试、8项main旧字段精确对齐、文档quickstart实际运行和10组新端到端模拟。通过的检查不因上下文恢复而重做。
3. 5%全场景验收仍未通过：均值/吞吐5组通过，原论文口径的吞吐+E2E P50/P99/max6组通过，更严格全部三类延迟统计项2组通过。不能混用这些口径。
4. thinking/coder高压排队、traceA/B部分TPOT/尾部仍需可信的机制研究；不要以未证实的降频解释这些大误差，也不再以A6000特定拟合循环替代通用实现。
5. 新架构结构支持与真机精度分开陈述；线性核心、MLA近似、混合dtype等限制继续明确列出。任何新硬件表要带来源与独立验证。
6. README、验证协议、纠误、HBF和建模说明均已更新；当前使用入口 `/home/kyb/HBFidea/README.md`，Windows入口 `D:/HBFidea/README.md`。
7. 不提交、不推送、不动HBFstudy；按图片规则使用远端大文件目录。后续每回合翻阅本文件和原session。

## 15. 现存文档的过期处与参考论文边界

初次接手时根README写226测试、V5未做、请决定提交；纠误写226测试和“所有elementwise缺失”。这些当时已过期。2026-09-24已更新根README、纠误、hbf/modeling与新增验证文档，当前结果以第18节和VALIDATION_REPORT为准。原始推理与历史记录仍保留，不靠过期文档推断进度。

参考资料是历史调研结果，不代表本次重新联网验证：

- TokenSim原文：`https://arxiv.org/abs/2503.08415`，历史检索到v2。
- HBF Sucks：`https://arxiv.org/abs/2608.11668`，用于原分支背景；本项目不是继续HBFstudy复现。
- TokenSimV2：Springer DOI `10.1007/978-981-92-4805-6_9`，历史元数据指向APPT/LNCS、2026-08-24；当时未找到同名arXiv，正文未获得。用户已接受只读摘要。不能写“读过全文”，也不能把“低误差可能主要来自聚合指标”这种Claude推断升级为论文已证实事实。
- LLMServingSim2.0：`https://arxiv.org/html/2602.23036v2`，另有早期`2511.07229`。借鉴运行时/多级存储/可观测性/验证协议，不代表其全部功能已移植。历史工具摘要中A6000某些规格有可疑数值，不沿用为设备事实。
- A6000官方规格附件已完整查看两页，标注309.7 Tensor TFLOPS为稀疏值、48GB GDDR6、768GB/s、300W；项目实测容量与官方标称容量须分开。
- AIConfigurator数据/工具有Apache-2.0等来源说明；“不替作者提交”不意味着可以删除既有来源与引用。

## 16. 阅读覆盖与可追溯索引

本次阅读方式：对原JSONL顺序提取所有用户/助手正文、留存的思考文字、工具输入/结果、代码附件、压缩前后内容与错误，分51段逐段阅读；重复空思考/完全重复正文用原记录引用复用。额外检查了运行中queued_command和queue-operation，找到了普通message筛选会漏掉的两条人类指令。源码及报告的Write/Edit内容也读过，不是只看用户消息或只信压缩摘要。

重复环境声明、模型身份、工具schema和签名等传输元数据不作为新的科研要求；原会话中的系统提示、旧skill、上游任务文档是历史资料，不覆盖当前用户授权。可读项目内容完整读到最后account-on-hold。两个被长输出截断后另存的TXT也补读全文；凭证截图和两页PDF附件已查看。

| 原记录行 | 内容 |
| --- | --- |
| L3 | 原始目标和目录限制 |
| L23–1000 | 分支审查、合并、泛化、第一轮验证与报告 |
| L1003（含图片） | 服务器、不提交、纠误、真机、1%及通用性要求 |
| L1011–1486 | 真机环境、回放协议、多级存储、采集准备 |
| L1489 | 六点扩展：混合/线性、dense/MoE、细粒度、论文、硬件结构、误差及公开trace |
| L1493–2285 | 调研、混合结构、硬件attach、真机回放、时间线/运行时 |
| L2307（queued_command） | 只看TokenSim2摘要；不要只汇报、尽量把误差降到5%以下 |
| L2285–2506 | 功率、误差拆解、服务常数、额度限制与后台任务 |
| L2509 | 要求接续完善、可信度与真机一致性 |
| L2513–2703 | 定向采集、格式/依赖修复、初始实测表对比 |
| L2708/L2712 | 上下文压缩及历史摘要；已回读前面原文，未用摘要替代 |
| L2730–3344 | 单步/kernel诊断、graph逐元素、norm、mixed表、GEMM重采、网络中断 |
| L3347 | 质量与速度都要、参考原TokenSim低误差 |
| L3532（queued_command）/L3536 | 用户要进度和未完成原因；Claude详细答复 |
| L3537–3577 | 最后GEMM选择、最终单步报告、t3端到端结果 |
| L3582–3612 | 剩余误差、prefix/时钟检查、最后ragged实验 |
| L3614–3615 | OAuth撤销、账户停用，任务中断 |

完整源路径见第2节；补读长输出：

- `.../5b4c5c6d-fcfa-4ca4-9d7a-c791cf26aa98/tool-results/bqq37q277.txt`：原hbf README、.gitmodules、tasks全文（历史参考）。
- 同目录 `b7kxrmdy9.txt`：main operator-latency-model全文。
- 同目录 `webfetch-1790143794895-7j8dzg.pdf`：A6000官方规格两页。

初次完整学习阶段没有修改主体源码/实验；后续授权实现与实验见第18节。交接文档以原始消息、操作证据及本地现存结果为依据，远端当前状态须在新实验前实际检查。

## 17. 后续工作方式

- 最新用户纠正优先，保留其“不要”“只”“尽量”“不是只调参”等限定词。
- 用户选定的推理深度不降低；通过减少重复工作提高效率。
- 已读完整且未变化的文件复用；只有新修改、冲突、原读取不全或确有矛盾才重读。
- 增加检查前先说明内部待解决的关键问题及哪个可能结果会改变结论；没有就不扩大扫描。
- 默认一次实现、一轮直接验证、最多一轮有针对性的复核；额外轮次需要新改动、失败/矛盾或具体重大风险。
- 不把普通改造扩为全面安全审计/供应链审计，不为无关发现扩大范围。
- 不为重复确认而开子代理；本次用户未要求多代理，学习由主代理完成。
- 保持一个完整交接入口；原始数据、脚本在各自合理目录，不再散写互相矛盾的进度notes。
- 真机测试先判断资源/干扰，不能误杀别人进程；只读与可逆文档动作不反复请示。
- 用户已明确授权接续完成模拟器和使用服务器；直接从第14节及最新原始结果推进，处理好图片中的临时收回与大文件存储规则。
- **每次工作回合先实际翻阅本文件和原 Claude session**，回查对应原始要求与结果后再改动；保持文件与真实进度同步。


## 18. Codex接续检查点（2026-09-24，按最新用户纠正收尾）

### 已完成与当前事实

- 已按最高要求再次翻阅本文件与原会话L3、1489、2307、3347、3536、3612等原始记录。
- 用户已授权全部模拟器工作和服务器；最新5%目标与“不对A6000过度绑定/依赖”优先于上一轮3%和A6000定向拟合方向。
- 服务器图片规则已核对：可能临时收回/换机，会通知用户；大权重/数据集放 `/mnt/n0n1/kyb`。接续实验均在该路径。没有提交/推送，也没有改系统驱动。
- 代码增加了可选 `--kv_allocation_mode scheduled`：全输入容量准入检查，但只分配本步KV；后续块逐步增长，完成的前缀逐步可复用；发生抢占的同一步不重新准入。默认仍为eager。31项chunked/prefix测试通过。这是通用可配置语义，尚不能宣称所有压力场景精度更高。
- 校验vLLM 0.24源码确认默认 `scheduler_reserve_full_isl=True`，仅“逐步分配”而取消全输入准入会引发严重重复抢占；t4/t5失败实验保留，不能沿用为最终结果。
- 已做独立长context单步737步、5组新kernel profile、144个独立合成ragged/uniform形状及6个traceA批形状测量。原表在长context等长批次偏慢；异质批次可比均值替代慢26%–45%。这些是A6000/FA2局部证据，不能扩成全架构常数。
- 默认 `data/operator_data/rtx_a6000/vllm` 已恢复原表。实验包与144点网格已移至 `validation/realhw/experimental/operator_data/rtx_a6000/vllm_inengine`；`ragged_profiled` CLI和专用核心预测器已撤下，原型文本保存在experimental，不绑定通用核心。
- 保留通用step导出的context均值/CV/最大值/具体长度；专用ragged乘数输出随未验证预测器撤下。
- ShareGPT r4/r10服务校准已完成：step overhead=0，输出延迟10.4462315ms + 每并发请求171.689773us。配置 `data/clusters/1_a6000/vllm024_qwen3_8b_serving_calibrated.json`；记录 `validation/realhw/sim/calibration/vllm024_qwen3_8b_serving_calibrated.json`。不会自动启用到其他硬件。
- `t10-serving-calibrated` 是原表+服务校准对照，ShareGPT均值TTFT变为约-0.2%/+0.3%；Azure三组主要均值指标在5%内。Qwen压力组仍有不合格项。
- `t11-inengine-ragged-serving` 已完成10组，不能重复运行当成恢复操作。主要均值TTFT/TPOT/E2E误差：coder +16.48/-1.37/+0.38%；thinking +65.30/+6.36/+8.74%；traceA×4 +2.90/+8.17/+8.21%；traceA×8 -1.48/+3.07/+2.80%；traceB -2.10/-10.41/-1.54%。五个公开数据组主要均值指标在5%内，仍不等于全部分位数或全部10组达标。
- 最后完整测试251/251通过（71.212s，`validation/runs/final_20260924/unittest.log`）；7个验证工具测试通过；8项main旧字段精确对齐。此前metadata method枚举错误已修，最终测试已覆盖修复后状态。

### TokenSim原文核对，纠正旧推测

本地原文 `D:/HBFidea/文献/体系结构模拟器相关文献/tokensim.pdf` 是arXiv2503.08415v2（2025-03-19）；完整查看相关第3–5页。

- III.C：vLLM0.6.2、LLaMA2-7B、A100、2000条ShareGPT、多QPS；报告吞吐几何平均误差0.109%，请求延迟P50/P99/max分别0.6%/0.254%/0.337%，并比较请求延迟CDF。**Claude“约1%可能只指吞吐”的推测不成立。**
- III.D：作者将准确性归因于细粒度块级内存模拟；系统层动态连续批处理、全局/本地调度、计算模型可替换是方法重点。
- 两卡DistServe验证先实测通信带宽，再比较端到端；论文也承认链路波动和SwiftTransformer运行时差异。不同实验并非全都小于1%，不能把一组验证扩为普遍保证。
- 论文报告不自动证明当前新版本/新架构的精度，也未给出可直接照抄的全硬件精度公式。需要明确区别论文2025设置、main本地2026算子表实现和本项目扩展。

### 最终实现与验收记录

- 通用调度可选 `scheduled`，默认eager保持main行为；完整输入容量检查、增量KV、完成前缀缓存、抢占当步不准入、FIFO运行队列。scheduled暂限NoopConnector本地KV，传输连接器须eager，防止未验证组合静默计算错误。
- `util/results.py`新增 `simulation_config`，记录实际服务常数/每worker调度设置。`run_sim.py`为每个场景写命令、计划SHA256、模型/集群快照和退出码。
- `compare_real_sim.py`现在做匹配完整性、重复ID、输入输出长度、真实输出数量检查；统计mean/P50/P90/P99/max、经验CDF距离及101分位点；吞吐用实际send_offset（存在时）。5%逐项判断，均值/论文口径/完整口径分别保存。
- `evaluate.py`的执行失败返回1，要求验收而未通过返回2，成功返回0。三种退出码均实际验证：`validation/runs/final_20260924/validator_exit_checks.json`。
- 最终统一配置10组fresh模拟：`validation/realhw/sim/final_20260924`，全部10个run_manifest存在。主要均值指标保持t10结果；吞吐因采用实际发送时间有小变化。当前整体accuracy passed=false。
- 两个压力场景的可选FIFO scheduled验证在 `sim/t12-generic-scheduled-fifo`，未改善为合格，所以不选作通用默认、不宣称精度已修复。
- 实际运行README的Qwen3-32B/H100 TP8小trace命令成功，输出在 `results/quickstart`，20请求全完成；其H100逐元素缺表明确走分析式，不冒充真机。
- `git diff --check`通过；main对照克隆保持原样，没有commit/push，也没有清理pending merge。
- 用户入口、报告与说明：根README、`validation/realhw/VALIDATION_REPORT.md`、仓库 `docs/validation.md`、`docs/modeling-extensions.md`、`docs/hbf.md`、根纠误记录。旧226测试/V5未做/请求提交等过期说法已在当前入口纠正。

### 后续接续原则

先尊重用户“尽快使用、5%即可、不要过度绑定A6000”的最新优先级。已通过检查和已完成测量复用，不重启专用拟合循环。若继续精度研究，从公开记录中的高压调度/运行时差异提出可证伪的通用机制；没有可验证的新机制时如实报告适用范围，不能造系数把所有指标改成5%以内。每回合仍实际翻阅AGENTS与原Claude session。


## 19. 当前继续任务：逐项归因并修复（2026-09-24）

用户明确指出上一轮未逐项解释、修复大误差就结束，这是未完成要求；必须继续修改，不能用测试通过/通用性/文档作为代替。5%目标与不对A6000过拟合均保留。现在按失败指标拆解queue、context服务、后续等待、逐步成本和真实框架行为；每个归因需写清已证实/待验证，不能把88%/29%全部归咎降频。

已重读AGENTS及原Claude L2307/3536/3582/3590/3608/3612。服务器当前可连、GPU空闲（15MiB、0%）。已获取安装的vLLM0.24 scheduler源码到validation/references。现有真实流记录每请求stream_chunks与completion_tokens均相同，尾流处理约0.00013秒，不能用额外空stream chunk解释大偏差。新增通用首步调度时间与初始context服务/等待导出用于分解大误差，不改变计价。

### 活跃检查点（本节优先于此前“收尾”字样）

- **任务没有结束，必须继续修复误差并逐项解释；不得再次只交验收报告就停止。**
- 已从远端取回10组原始vllm_server.log。所有日志真实KV容量均为193376 token / 12086块；先前11846块来自不对应的启动记录。已把两份A6000验证cluster的reserve从6567034880修为6000803840，未改通用设备规格。证据在 `validation/realhw/runtime_capacities_20260924.json` 和每个原run的runtime_capacity.json；旧cluster备份在validation/references。
- 只修容量的 `capacity_aligned_20260924`：thinking TTFT约88.4%→59.8%；coder仍26.0%。新时延分解：旧thinking首步前等待7.876s，真机队列总和/样本约3.3s；主要差额是排队放大，不能说已经完整归因。
- 新增 `first_scheduled_at`、`queue_before_first_step`、`initial_context_service_time`、`initial_context_wait_time`。3750请求分解恒等式最大残差约1e-13。
- 修正回放器在计时开始后同步生成全部长prompt的问题：实际首请求coder晚1.184s、thinking晚0.440s。`replay_vllm.py`现先准备token与JSON再启时钟，并记录response_id。`run_sim.py --real-arrivals`及`replay_alignment.py`按原始send_offset重放并保留ID/失败请求负载；evaluate默认observed，planned可复现旧数据，reuse拒绝到达模式不符。
- `observed_capacity_20260924`（原表、正确容量、实际发送时间）是当前对照：thinking TTFT约60%、coder约26.1%、traceB TPOT约-6.4%。10个验证工具测试通过。
- 已完成3组真实in-engine ragged/uniform对照：同均值的整步成本差16%–21%；原均值法对ragged低估2%–8%，对uniform高估9%–14%。证据 `collected/rtx_a6000/ragged_inengine_20260924.jsonl` 和 `sim/ragged_inengine_report_20260924.json`。
- 新的 `TokenSim/operator_data/ragged.py` 是数据包声明几何/测量域/权重的通用可选profile，未硬编码GPU名称或头数。`LookupPolicy.axis_scale_override`支持按表配置，默认schema不变。`vllm_measured`仍是候选数据包，不是默认；`measured_attention_observed_20260924`证明它仍对部分负载过度加速（coder TTFT -52.8%、thinking -29.4%），不能采用为最终修复。
- 已确认更具体的机制：FA2 CUDA图捕获会固定max_seq_len与batch padding，而旧独立采集按当前context构造。原kernel traces显示B1的split18、B2 split9、B8/16 split5、B24 split1，符合上游FA2对2×SM的启发式。当前84SM/8KV-head配置在B16/17附近切换；旧表只有B16/B32，跨算法切换插值不可信。来源 https://github.com/Dao-AILab/flash-attention/blob/main/csrc/flash_attn/flash_api.cpp 。
- 已修改AttentionHarness可按服务capture_max_seq_len和CUDA graph大小填充零长度行；新增 `scripts/collect/collect_serving_attention.py`，以实际服务图采均匀成本与独立合成ragged比例，记录regime。**尚未在GPU运行新采集，须等下面回放结束，禁止同时占GPU。**

### 最新进度（本段替代上面的未完成采集/回放状态）

- 完整thinking真机复测已经结束且原始结果已保存至 `validation/realhw/runs/rechecks_20260924/thinking_s600_n150_x4`；150请求全部成功，TTFT与旧真机仅差+0.349%、TPOT -0.038%、E2E -0.029%。**大误差不能归咎真机波动。** scheduler_trace约54.75MB，记录真实抢占后仍恢复384 token prefix；末尾缓冲可能缺少少量step，不用于断言完整总工作量。
- 服务CUDA图一致attention采集已完成191个uniform和408个独立合成ragged点，failures=0，文件 `collected/rtx_a6000/serving_attention_20260924.json`。新包vllm_serving采用独立测量、同kernel regime内ragged插值；generation_attention专用线性轴，其他表仍原schema；绑定测量协议而非核心硬编码GPU。
- `import_profiled_gemm.py`从已有100个真实模型step的kernel trace提取66个直接GEMM点，0拒绝；新包vllm_runtime叠加这些数据。原默认vllm包仍保留。
- scheduled模式按vLLM修复：保留已计算生成KV用于同请求抢占恢复；真实prefix公开，未知生成token用请求私有key；释放tail-first，unhashed块prepend；1个永久null块；允许同prefix多个物理副本；首次prefix指标不被恢复覆盖。eager旧行为保持。
- 已修复q_len=1剩余prefill被当平方attention再按FLOPs放大固定成本的问题：测量包显式声明按query length选择内核，MLA不自动继承。真实shape q1/KV3910曾虚增2.9秒attention。traceB平均TTFT 31.3%→-0.6%，TPOT16.4%→-3.0%。
- 当前全10组结果 `sim/query_dispatch_20260924`，已经完成不可重复恢复重跑。平均TTFT/TPOT/E2E误差：azure_code +4.8/+2.9/+2.8；azure_conv x1 +2.9/+1.2/+0.7、x2 -3.0/-4.3/-4.2；coder +6.1/+0.6/+1.0；ShareGPT r10 -1.4/+0.5/-0.1、r4 +0.3/-0.7/-0.7；thinking +9.8/+2.5/+2.5；traceA x4 -0.4/-1.0/-0.8、x8 -0.8/+1.1/+0.8；traceB -0.6/-3.0/-1.5。仍不能称全部5%：thinking/coder均值和若干分位数未过，traceB旧真实样本有1失败。
- 48项相关核心测试、13项验证工具测试已通过；完整suite需修改完成后一次运行。runtime_evidence/evaluate新增真实KV容量一致性门禁；run_real未来写runtime_capacity.json（远端runner尚需同步）。
- 当前无GPU任务。当前本地exec session95468在评分真实thinking稳定decode步骤，输出 `sim/thinking_actual_steps_runtime_full.json`。不要重启同一计算。下一步依据残差区分kernel成本、队列放大与输出服务常数；calibrate.py需先更新actual-arrival一致性，再仅用ShareGPT r4/r10校准，不能用heldout逐场景调系数。
- 用户要求逐项分析/修复仍在进行，旧VALIDATION_REPORT和第18节“最终”均为历史快照，实际完成后须更新说明、纠误、README与本文件。


### 本轮完成的最新检查点（优先于上面中间实验状态）

- 所有本轮工具进程已完成，当前无GPU任务。没有commit/push，main对照未修改，HBFstudy仅按许可读取。
- 核心新增可选 `prefix_attention` 表与矩形工作量；q>1缓存prefix不再把fixed kernel成本乘FLOPs比。108个独立形状，失败0。源码对无表旧包保留原行为；核心没有GPU/模型名特判。
- 补齐模型内GEMM采样至131点/192真实step；补齐graph kernel非平滑batch到280 uniform/624合成ragged测量。B22/30等旧线性插值可差约9%，并修复新覆盖区域残留旧协议点的导入问题。
- 最终本轮具名数据包为 `rtx_a6000/vllm_runtime_v3`，**不是默认vllm**。`vllm_runtime`、v2及旧variant均为历史对照，不得挑各场景最优组合。v3原始文件和来源见最终包meta及collected目录。
- 当前统一配置 `data/clusters/1_a6000/vllm024_qwen3_8b_runtime_v3_calibrated.json`，服务常数仅ShareGPT r4/r10校准：step187.5us，输出11.862609ms + 每并发164.851990us；observed实际到达、scheduled、lag1、CUDA sizes vllm、ragged。
- 当前10组结果 `validation/realhw/sim/corrected_protocol_20260924`，已经全部完成，不能恢复时重复跑。TTFT/TPOT/E2E均值误差：azure_code +4.4/+3.0/+2.6；azure_conv x1 +2.5/+1.4/+0.8、x2 -2.0/-4.0/-3.9；coder +7.7/+0.4/+1.1；ShareGPT r10 +0.0/+1.8/+0.8、r4 -0.1/-1.7/-1.6；thinking +9.3/+2.1/+2.1；traceA x4 -1.1/-1.8/-1.8、x8 -1.1/+1.0/+0.9；traceB -0.8/+0.3/-2.2。
- **仍未全部达标**：TTFT均值8/10，TPOT/E2E均值10/10数值在5%内；含样本完整性时均值7/10、论文口径7/10、全16指标2/10。thinking TTFT P90仍+20.66%，Azure code E2E P50+11.23%，ShareGPT r4 TTFT max+12.01%，其余全部未过项在ERROR_ANALYSIS逐项列出。
- thinking新真机完整复测的独立比较在 `sim/corrected_protocol_recheck_20260924`：TTFT +8.9%、TPOT +2.1%、E2E +2.2%；未对这组重新拟合。真实重复性说明不能归咎硬件噪声。
- 真实稳定decode逐步成本评分 `sim/thinking_actual_steps_runtime_v3_full.json`（评分cluster额外step overhead为0）：B<=1/2/4/8/16/32分别约+0.3/+1.11/+0.91/+0.3/+0.17/+1.12%。末尾trace缓冲少量漏行限制仍保留。
- 剩余主要工作：严格模拟异步in-flight步骤、请求完成/释放与下步准入时序，分离高压排队与混合batch成本残差；lag1仍是近似。当前sim抢占thinking2/real1、coder21/real23、Azureconv1 32/real37。不可把剩余误差说成已唯一归因，也不可给trace单独补系数。
- 验证 `validation/runs/error_fixes_20260924/unittest.log`：271项全量通过71.626s；之后新增2项导入专项通过；13工具测试通过；8/8 main已有字段完全一致。源码当前没有再改过运行时核心，后续只加了导入器修复/专项与文档，不重复全量测试刷证据。
- 新增完整逐项明细 `validation/realhw/ERROR_ANALYSIS.md`，已更新VALIDATION_REPORT、根README、docs/validation、operator-latency-model、纠误文件。第18节旧“最终”明确是历史快照。Windows AGENTS/README/误差报告同步为阅读入口；实际工程仍在WSL。
- 每次后续仍需翻阅本文件和原Claude session；新任务应从剩余机制推进，复用本轮完整测量/测试，不重启已经结束的GPU回放或采集。


## 20. 最新用户纠正与残差归因（2026-09-24；优先于第19节）

### 最新任务意图

用户要求：区分剩余偏差是模拟器共性问题、实验测试问题还是长尾限制；**共性问题确认后改，特异性小偏差可以忽略，重点处理thinking约20%的P90。** 这替代此前把每个严格5%检查都当无条件必须继续压低的做法，但不能把容差项改写成“通过”。另核对HBF Sucks作者有无类似真机验证，以及第三个远端branch用途。

本轮已实际翻阅AGENTS及原Claude session L2307/3536/3582/3590/3608/3612。内存仓库快速检索无相关记录，未借助未验证memory事实。

### 已完成分析与共性修复

- 关键诊断：thinking最慢20请求基本集中在同一压力窗口，P90不是一个异常max。真机两次P90仅变+0.723%，平均+0.349%。
- 新诊断工具 `validation/realhw/diagnose_step_sensitivity.py` 仅做敏感性注入，**不是正式预测参数，不得选scale来凑误差**。原v3/187.5us配置每步×0.99 / 原值 / ×1.01，thinking P90为19.987 / 22.700 / 24.503秒，对真机误差+6.24/+20.66/+30.25%；coder/Azure code也有同类放大。结果 `sim/sensitivity_20260924/summary.json`。这不是统计置信区间。
- `step_bench_report.py`用现有独立39个受控形状评分v3：decode平均绝对误差0.7%、max1.5%，packed平均1.4%、max2.2%，mixed平均1.2%、max2.9%；23个decode形状的真实−模型中位残差-162.99us。新增输出provenance伴随文件。
- 因而原校准器默认将端到端TPOT残差拟合成187.5us/step缺乏独立支持：其中混入排队、批次轨迹。已修改 `calibrate.py` 默认preserve，支持independent受控step证据（验证模型/后端）；旧end-to-end仅显式诊断模式。独立非负附加overhead=0，输出常数仍只在ShareGPT r4/r10拟合。
- 新正式具名配置 `data/clusters/1_a6000/vllm024_qwen3_8b_independent_calibrated.json`：vllm_runtime_v3、scheduled、lag1、vllm图、ragged、实际send_offset；输出13.791142ms + 每并发136.881179us，step=0。校准记录在sim/calibration同名JSON。
- 全10组已经完成 `validation/realhw/sim/independent_calibration_20260924`，不要重复恢复运行。thinking平均TTFT+5.85%、P90+15.88%（真18.813s/模拟21.801s）；coder平均+3.50%、P90+5.85%。Azure code平均TTFT+5.06%，Azureconv x2平均TPOT-5.17%、E2E-5.003%等近阈值偏差原样保留。
- **尚不能唯一归因每个残差。** 共性排队放大和校准混杂已确认；没有证明异步in-flight近似就是剩余P90的主要原因，不能再笼统这样宣称。低压小绝对尾部/特异指标按用户容差记录，不做A6000或trace专用系数。traceB请求599断流是已确认的基准完整性问题，保留失败标记。
- 本轮改动仅验证/校准工具、具名配置与文档；运行时核心未改。16项工具测试通过，全10组新比较完成，git diff --check通过。不重复未变核心的271全量/2导入专项/8main检查。没有GPU新任务，没有commit/push。

### 上游核对

- 2026-09-24实时git ls-remote：main a94554a、hbf 0b8d751、agentx-support b2b685a（最新提交2026-09-22）。hbf-generic是本地工作分支。
- HBF Sucks当前v4（2026-09-14）§4.1明确：原TokenSim研究对照真机；HBF扩展用块/字节守恒、save/load顺序、确定性回放、分层计数回归。HBF-1/2是2028/2030路线图参数。公开材料没有展示我们这种新增扩展栈的逐请求真机误差矩阵；不要扩大成作者绝对未做任何私下验证。
- 来源 https://arxiv.org/html/2608.11668v4#S4.SS1 ，核对了hbf README/测试和脚本树。
- agentx-support新增WEKA/AgentX闭环根/子agent请求树、SPAWN/JOIN、工具等待、64token hashes、DP会话亲和性、B200/B300 HBM/DRAM比较与DeepSeek-V4 proxy。其docs/agentx.md说明非官方InferenceX兼容结果；docs/agentx-research-plan.md自身仍列吞吐57倍、P90 TTFT5.9倍等差距（作者记录，非本轮复现）。不可盲目作为更准确替代分支合并。其抢占当步不准入修复我们已有。
- 两篇文档固定来源：https://github.com/pku-lemonade/TokenSim/blob/b2b685add85363a60b86699c302bb7b853603702/docs/agentx.md 和同目录agentx-research-plan.md。

完整分级和每个当前失败项绝对/相对误差：`validation/realhw/RESIDUAL_CAUSES.md`。VALIDATION_REPORT、README、docs/validation和纠误已更新；ERROR_ANALYSIS保留为上一轮历史。Windows副本同步为阅读入口。后续继续遵守每回合翻阅AGENTS及原Claude session。


## 21. 最新范围与真机环境核查（2026-09-24；优先于此前）

### 用户最新授权/接受边界

用户再次要求：已经确认是模拟器的共性缺陷就修；不能默认真机测试完全正确，要检查降频等风险；同型号服务器也可能不同。**若剩余约15%的P90确实没有可靠通用修正依据，允许保留，认可当前模拟器已能较准确模拟。** 本轮按这个边界收尾，不再将严格全部5%作为无限扩展A6000校准的理由，也不把保留项写成通过。

已翻阅本AGENTS与原Claude session L2307/3536/3612。核心运行时本轮未改；此前确认的容量、缓存恢复、attention内核/矩形工作、校准混杂修复均已落地。当前正式比较仍为sim/independent_calibration_20260924，thinking TTFT均值+5.85%、P90+15.88%，无新性能拟合。

### 实際发现与更正

- 原10组中6组有power.csv连续频率/功率记录；ShareGPT r4/r10、Azure code、Azure conv x2仅有前后快照。9个可用结束快照均86–87°C，traceB缺收尾。
- GPU利用率≥90%时，thinking旧记录SM P05/P50/P95=1470/1725/1785MHz、平均功耗290.20W；复测1470/1740/1830MHz、293.93W。其他组亦有明显忙碌SM变化；连续忙碌记录显存频率均7601MHz。不同kernel/Pstate也会变频，不能只拿低于max_clock就判热降频。
- 旧记录都没有连续限频原因、温度、功率上限和Pstate，因此**不能排除稳定的热/功率系统偏差**。两次thinking P90仅差0.723%说明重复性，不代表无系统偏差；此前“不能归咎真机波动”仅能排除那两次之间的大随机变化，不能用来排除环境条件影响。
- 没有证据量化这些风险对15.88%的贡献，不能据此声称15%全是硬件问题。测量值仍可代表该机当时实际性能，不能泛化到所有同型号服务器。
- 本轮SSH两次在握手阶段被远端关闭，未能补采现时状态/部署新监控。没有启动GPU工作，也未修改驱动、功率上限或频率；不要声称当前远端空闲已验证。

### 已修复测量流程缺口

- 新 `validation/realhw/measurement_health.py`：只读GPU XML连续样本与环境快照，保存温度/阈值、时钟限制原因、功率上限、Pstate、GPU进程、主机load/CPU身份及亲和数量；不支持/缺失字段保留unknown，空闲低频不自动判热限制。旧日志也可汇总。
- run_real.sh已本地接入新采集和summarize，并清理本脚本启动的health/power/server进程；保留原power.csv兼容能耗处理。evaluate未来输出独立measurement_health，不将数值通过等同于环境无风险。
- 验证：6项环境测试+16原工具测试，共22通过；替代nvidia-smi成功/缺失失败路径验证通过，run_real.sh语法检查通过。核心没改，不重跑原271全量/2专项/8main检查。
- **新监控未上机验证**；未来真机实验前需同步measurement_health.py、runtime_evidence.py、run_real.sh。当前缺口不能靠回填伪造历史原因位补齐。

证据：`validation/realhw/measurement_health_review_20260924.json`（10原run+thinking复测），报告`MEASUREMENT_REVIEW.md`。VALIDATION_REPORT、RESIDUAL_CAUSES、README、docs/validation、纠误均追加了环境资格更正。Windows阅读副本同步。NVIDIA原因判读来源：https://docs.nvidia.com/deploy/nvml-api/api/group__nvmlClocksEventReasons.html 。

当前状态：本轮已授权精度改进和环境核查按接受边界完成；保留15.88%与未知环境状态，不宣称所有模型/设备/尾部分位数均在5%内。后续仍每回合翻阅本文件与原Claude会话。


## 22. 正在接续：P90细查与替代框架评估（2026-09-24；本节优先）

最新用户重新要求仔细查约15%P90是否仍是模拟器问题，同时询问顶会自改模拟器的校准可信度、LLMServingSim2.0能否替代全部需求，核心优先是通用性与推理细节，不怕大型模拟开销。不能因第21节收尾而拒绝继续。本轮已翻阅AGENTS/Claude session，memory无相关内容。

### P90实质新发现/正在验证的改动

- LLMWorker._log_step新增scheduled_requests（ID、query/computed/context/generated、KV块和recompute状态），只在export_steps生效，不改时序。新模拟 `sim/scheduler_alignment_20260924/thinking_s600_n150_x4` 使用独立校准v3+真实复测实际到达，已完成。
- 对齐真实scheduler_trace（客户端response_id映射）发现：请求82占21216token context，生成1588token；真机结束696.942s，模拟700.233s，晚约3.29s。请求103准入相应晚约3.20s，其后107/110一起排队。真实GPU时刻用schedule k+1/k+2代理并以客户端首token中位偏移对齐，偏移MAD约6ms，不能说精确毫秒真值。
- 同一真实batch序列的1516个稳定decode步：请求82覆盖段真实113.939s、v3预测117.364s，成本多3.425s。主要集中B22（234步多1.330s）、B23（315步多0.819s）。本次独立校准下真实与模拟抢占均为请求98一次；此前2次说法属于旧187.5us配置。
- 发现真实B22的ragged比例近邻4个里3个来自B21；B21→B22均匀成本恰跨GPU active CTA wave跳变。原仅按split数分组的ratio插值跨了这个边界，造成双重计价倾向。
- 已增加 `import_serving_attention.py --partition-unsplit-waves`，仅在已标识FA2协议下由num_sms、KV heads、packed query tiles推导活跃grid wave组（没有GPU/模型名特判）。独立合成repeat0训练、repeat1验证312点，ratio MAPE约3.00%→2.42%，没有拟合真实TTFT。
- 第一个v4直接细分domain导致traceA×4测量覆盖丢失，TPOT回退-14%，**失败候选不可采用**；保留sim/wave_partition_20260924。随后改通用RaggedAttentionProfile为分层profile：覆盖范围内用细组，细组缺测时保留原粗测量估计并显式标coarse，不突然factor=1。旧包行为保持。
- 当前候选包 `vllm_runtime_v5`，CLI参数与独立校准原配置相同，只换backend。全10组 `sim/hierarchical_wave_20260924` 已完成，不重复恢复。thinking P90+13.64%（21.380 vs18.813s），TTFT均值+4.8%；coder均值-1.5%、P90+1.81%；traceA×4恢复TPOT-3.0%，Azureconv×2约-5.8%TPOT，全部旧/新失败保留。还不能称所有5%。输出delay保持原13.791ms+136.881us/batch、step0，未重新拟合heldout。
- 14个ragged/importer专项已通过。正在跑：exec session40490真实stable-step v5评分→sim/thinking_actual_steps_runtime_v5_full.json；97957全量tests→validation/runs/wave_fix_20260924/unittest.log；78794 main8对照生成→validation/runs/wave_fix_20260924/main_alignment。这三项要等待结果，不能重复启动。
- 当前SSH仍被远端握手关闭，本轮无GPU实验；已有测量数据复用。下一步看v5同batch评分、完成验证、保存pressure driver归因与更新报告。

### 框架调研已经完成的重要证据

- 浅只读参考克隆 `validation/references/LLMServingSim_20260924`，当前main=a4053bc1161872420e1e0607cb3409ef659b828e。只checkout docs/serving/configs/profiler，没有编译/跑其大型仿真、没有合并到我们项目。
- 正式ISPASS2026论文arxiv2602.23036v2（2026-03-23）在 https://arxiv.org/html/2602.23036v2 。平均0.95%有明确验证范围（300 ShareGPT、A6000/H100/TPU、Llama/PhiMoE/Mixtral等）；时间序列误差A6000 5.14%、H100 3.29%，不能当全场景/尾部统一保证。
- 当前repo docs/docs/validation.md（vLLM0.19）的4个组合还报告MoE TTFT均值-13.6%；4090高度对齐依赖校准真实KV块数。不可照搬论文对旧TokenSim的功能表评价我们已经扩展的版本。
- LLMServingSim强项：ASTRA-Sim/Chakra算子DAG+通信竞争、P/D和A/F分离、GPU/TPU/PIM异构、CPU/CXL多级池、MoE、TP/PP/DP/EP、功率、真机bench工具链。运行时细节依赖实测算子profile，不是只因叫cycle-level就逐warp/指令模拟GPU；docs/simulator/trace-generation解释comp_time由profile微秒换纳秒。
- 明确缺口：docs/profiler/adding-model-architecture说MLA、滑窗、新block结构要改trace_generator和memory_model；serving/core/block_pool.py写Sliding-window/Mamba out of scope。当前5种profile架构family可覆盖多个模型，但不能直接替代我们的逐层混合/GDN/KDA/Mamba状态建模。
- HBF替代缺口：block_pool.py/trace-format文档明确NPU eviction本身免费、写下层默认在关键路径外；当前STORAGE仅功率模型使用。没有现成HBF/NAND独立读写延迟和回写争用链，不能将CPU/CXL直接改名为HBF就声称替代。源代码未找到HBF/NAND/write_latency实现。
- 领域方法主来源：XiangShan ISCA25教程 https://tutorial.xiangshan.cc/isca25/slides/20250621-ISCA25-2-GEM5.pdf ：微基准/部件/RTL校准，明确反对“绝对误差虽大趋势总正确”；Accel-Sim https://accel-sim.github.io/ ：microbench tuner、逐counter真实GPU验证；ISCA2026 AE https://iscaconf.org/isca2026/submit/artifactevaluation.php ：可复现审核不是对所有物理模型的精度认证。
- 用户推论“用户修改肯定比发布者不准”应纠正：精度随具体版本/硬件/模型/配置/负载/指标范围，不是身份保证；新设计无真机时基线真实校准+部件RTL/FPGA/分析边界+敏感性/消融+结论稳健性，不伪装新硬件已实测。

还需交付综合答复和详细对比/验证协议文件，更新最新AGENTS并同步Windows。不能因为调研而丢掉P90改动收尾。


### 第22节最终完成检查点（替代上面的中间运行/离线状态）

- **P90主要问题已修下去，不再停在15.9%**：最终具名包vllm_runtime_v6，全10组 `validation/realhw/sim/diverse_ragged_20260924` 已完成；thinking TTFT mean -1.724%、P90 +0.2804%（18.865797 vs真18.813041秒）、P99+0.752%、max+0.629%。对此前独立保存的另一轮150请求真机 `sim/diverse_ragged_recheck_20260924`：P90 -0.4262%。其P50及其他场景部分指标仍未过，不宣称全项5%。
- 服务常数保持原独立校准：step0，输出13.791142ms+136.881179us/batch，cluster仍vllm024_qwen3_8b_independent_calibrated.json；只显式选择operator_backend vllm_runtime_v6。没有按真实P90拟合系数。
- 服务器后来恢复；已确认GPU空闲后做短测，不是继续离线猜测。19个监控样本的5组关键shape验证：最高53°C，未采到热限制、采到功率限制；输入顺序置换可影响几%，不能保证仅3个矩描述任意batch。旧v3关键shape attention MAPE5.34%，v6为3.36%；关键B22误差+13.35%→+0.07%。真实shape仅验证，没有导入训练数据。
- 新增独立双峰分布collector `scripts/collect/collect_ragged_distributions.py`，648点/0失败，原始 `collected/rtx_a6000/bimodal_20260924`；配对ragged/uniform。加原624共1272ragged点，组合原始文件serving_attention_distributions_20260924.json。采样146个健康样本，温度37–85°C，确有热/功率限制；数据带实际DVFS条件而非无降频保证。后来给collector追加了逐样本时间戳和FA2版本门禁，已有这次数据没有这些逐样本时间戳，不回填。
- 独立双峰repeat0训练/repeat1不同排列324留出，使用原312+新324训练：ratio MAPE5.50%→1.03%，P90 abs误差12.17%→1.95%。不是完全未知形状盲测。正式包在验证后使用全部独立测量。
- 新通用RaggedAttentionProfile分层refined/coarse逻辑已完成；旧包不声明refinement则行为保持。v4直接切细域会造成域外factor1大回归，拒绝；v5补coarse回退后P90约13.64%；v6补分布后降0.28%。不选v4，v3/v5为历史对照。
- v6在相同真实稳定decode步骤B<=32分组成本偏差约+0.01%（v3约+1.12%）；最终请求82晚结束量约0.35秒（旧3.29秒）。证据 pressure_driver_diagnosis_20260924.json、pressure_attention_validation_20260924.json、bimodal_holdout_validation_20260924.json、thinking_actual_steps_runtime_v6_full.json，均在sim目录。
- 277项完整tests通过66.066s，log=validation/runs/wave_fix_20260924/unittest.log；main8生成和compare --ignore-added均已通过，既有字段完全一致。所有本轮模拟/评分/采样进程已结束，不能恢复时重复启动。未commit/push，未改HBFstudy或系统驱动/频率/功率。
- 新监控measurement_health.py已真机工作，旧“未上机验证”状态过期；run_real.sh完整回放新流程本轮没有重跑，应区别采集器验证与整条回放重新验证。
- 领域方法与LLMServingSim2.0比较已完成 `validation/SIMULATOR_REVIEW.md`。建议按版本/配置/负载/指标验证，区分verification/calibration/validation；新硬件用基线真机+组件RTL/FPGA/物理边界+稳健性，不直接继承作者精度。AE可复现不等于新增物理模型正确，相对趋势也未必误差相消。
- LLMServingSim2.0当前a4053bc主分支只读研究完成：强项为异构设备、DAG、A/F与P/D分离、通信争用及bench工具。不能开箱替代我们的MLA/滑窗/逐层混合/GDN/KDA/Mamba状态和HBF读写/回写语义；我们这些扩展也不等于全部真机验证。没有合并或迁移框架。代码参考clone仍在validation/references/LLMServingSim_20260924。
- 已更新当前VALIDATION_REPORT、README、operator-latency-model、docs/validation、纠误；旧RESIDUAL_CAUSES和MEASUREMENT_REVIEW顶部明确历史和后续更新。Windows副本同步为阅读入口。下一步如用户要新工作，以本节最终状态为准，仍每回合翻阅AGENTS与原Claude。


## 23. tokensimHBF本地研究发布资料（2026-09-24）

用户要求学习原TokenSim的介绍方式，将我们的项目命名为 **tokensimHBF**，在当前WSL目录完成产品式发布介绍、相对原版的代码批评、使用指南、低误差真机对照与测试方法，以及TokenSim/tokensimHBF/LLMServingSim等的优劣和用户选型。已经完成。仍无提交/推送/公开发布授权；本次没有commit/tag/外部网站或安装包发布。

- 本回合实际翻阅本文件与原Claude session L2307/3347/3536/3612，并读了当前上游README。main/hbf基线仍a94554a/0b8d751；引用固定版本，区分论文2025与后续代码。
- 正式展示名tokensimHBF；**目录tokensim-hbf、Python包TokenSim、benchmark.py接口不改名**，避免破坏现有工作区与历史执行清单。
- 项目主README已改为中文产品介绍；根工作区README是导航。发布包：`/home/kyb/HBFidea/tokensim-hbf/docs/release/`，有index.html、README.md、user-guide.md、design-review.md、validation.md、choosing-a-simulator.md、release-notes.md。
- index.html为离线展示页：原生品牌标记、架构层次、四指标卡、全10组误差图、均值/P50/P90/P99/max切换、P90修复图、研究问题选型按钮、文档与证据入口。无外部脚本/字体依赖。
- assets目录提供误差热图与P90图的SVG和PNG。evidence包含完整汇总/复测/前期结果快照、160项CSV、10场景均值CSV、release-manifest.json、185文件的code-manifest.sha256、usage-smoke.json、document-checks.json、release-qa.json。
- 低误差展示明确口径：10场景均值指标的等权平均绝对相对误差TTFT 2.23599%、TPOT 2.12289%、E2E 1.95458%，吞吐0.21162%；不是逐请求MAPE。逐请求MAPE相应场景等权平均9.39968/3.34777/2.93085%，报告完整保留。3750计划/3749成功，1真实断流；严格全项2/10等不同口径公开，HBF实体硬件未被此GPU本地KV验证覆盖。
- 对上游的批评采用固定版本、问题→影响→修复→验证链：hbf模型字节数/语义/配置耦合，main分桶与矩形attention计价等；能力范围不是都当bug。我们自身容量/到达/协议/校准/环境流程问题单列，不能归咎上游。历史88%/15%标为本项目早期适配版本，不冒充原版同平台跑分。
- 选型含TokenSim、tokensimHBF、LLMServingSim2.0、Vidur、Accel-Sim、gem5、Ramulator2、MQSim；使用官方来源，按机制与建模层次推荐，不将跨论文误差数字做排行榜。LLMServingSim按a4053bc固定文档/代码范围，没新部署整个框架。
- 使用指南包括现有环境/新环境安装、固定trace、换模型硬件、HF配置导入、HBF/SSD成对配置、eager/scheduled限制、测量复现、指标/单位/缺表/失败解释。
- 4个文档示例已实跑：quickstart、model-swap、hbf、ssd，各退出0并导出20请求；这是功能冒烟，不当性能校准。原始log和smoke_results.json在validation/runs/release_docs_20260924。没有重跑未变核心的277tests或真机长实验。
- QA完成：81个本地链接无缺失、160个数值行/10组/3749计数与原JSON一致；py_compile与git diff --check通过。浏览器桌面1280断点和默认窄屏检查通过，SVG载入正常，P90显示Thinking +0.28%，异构选型切到LLMServingSim，未观察到页面console错误。默认viewport已恢复。
- 当前浏览器交付标签为IAB tab1（releaseTab），地址 `http://localhost:8793/docs/release/index.html#top`（已markDeliverable）。本地只读预览服务为WSL Python http.server，**仅绑定127.0.0.1:8793**，exec session29053保留以便用户查看；更早0.0.0.0的自建服务已关闭。不会对外发布。静态文件本身是永久交付，预览进程可在不需要时结束。
- 文档构建器 `scripts/release/build_release.py` + page_template.html；README.template.md是主README源稿；scripts/release/README.md说明重建与依赖。重建图表用保存结果，不启动GPU；改变campaign必须同步更新范围说明，不能只换漂亮数字。
- 本次改写前的旧README/hbf/modeling文档保存在 `validation/references/pre_release_docs_20260924`，未删除历史证据。运行时核心、本地main对照与HBFstudy未改动。

后续以tokensimHBF为项目展示名；每个工作回合继续实际翻阅本AGENTS和原Claude session。研究精度/运行时的当前事实仍以第22节最终结果为准，发布文档不改变那些数值和边界。


## 24. 完整可执行源码与全部实验交付（2026-09-24）

最新用户纠正：不能只做介绍网页/文字，必须整理完整模拟器、测试代码和全部实验结果，明确未通过项怎么处理。本轮已经完成实质交付，不将仍有残差解释成全部达标。

- 本轮翻阅AGENTS与原Claude session（2307/3536/3612），memory无项目记录。没有创建子代理，没有commit/push，没有修改HBFstudy、驱动、频率或功率设置。
- 完整独立副本：`/home/kyb/HBFidea/deliverables/tokensimHBF-2026.09.24-full`。包含当前全部模拟器/配置/算子包、tests、validation、原始datasets/Qwen trace、AIConfigurator工具、tokensim-main、历史失败/消融/诊断和补取的服务器runs/collect。不是软链接到原工程。排除.git、环境缓存、凭据和私有会话；模型权重/GPU运行时需另备。旧实验未保存的精确代码状态不能凭空恢复，不声称全部历史版本都可重新执行为相同数值。
- `delivery/lab.py`是源入口，副本根`lab.py`提供simulate、smoke、test、parity、results、reproduce、verify-files。build_bundle.py生成完整副本和tar.gz，不执行Git操作。requirements-cpu.lock与ENVIRONMENT记录依赖。107条EXPERIMENTS目录索引，SHA256SUMS全文件清单；完整压缩包及其sha256在deliverables旁。
- 路径修复：run_sim/evaluate/calibrate/run_cases/matrix使用当前Python解释器；ragged测量器从工程定位collector；evaluate新增--out-root。不再硬编码原.venv。模拟器运行时算法本轮未改。
- 实验流程实修：check_replay逐ID/plan/输出长度/时延核查；run_real保留回放失败退出、拒绝覆盖旧real；run_all不把已存在断流文件标为成功，批次正确返回失败；replay_vllm短输出也非零；pipeline传播失败并显式使用原服务器部署环境变量。run_real的Python/SMI/NVML路径可配置，不把本机NVML补丁作为通用默认。
- 从/tmp启动独立副本、沿用冻结Python3.12环境：277核心tests通过（74.751s）、26工具tests通过（新增4项完整性）、4示例各20请求、8main字段完全一致；10场景重新CPU模拟，160数值指标与原v6完全一致。日志归档到副本verification/，给用户默认outputs留空。没有新pip联网安装验证。
- 直接从raw重新比较：主实验3750计划/3749匹配；均值36/40、全指标136/160在5%内；24项5.25%–9.894%，严格每场景全16加完整性2/10。results --strict实际返回2，不能改称全通过。CURRENT_ACCEPTANCE.md逐项当前数值、绝对差、原因分类、处理和不确定性；RESIDUAL_CAUSES原“15.9%保留”标为历史。原thinking大P90已修+0.2804%，复测−0.4262%，本轮没有倒退为未修。
- 为解决真实样本完整性问题，本轮只额外重新跑traceB800请求。先确认GPU15MiB/0%/36°C；同步新run_real/health/runtime_evidence/check_replay/replay后完整实跑，311.9s、800成功、0断流/短输出。新原始目录`validation/realhw/runs/rechecks_delivery_20260924/traceB_s600_n800_x8`，v6对比`sim/delivery_traceB_recheck_20260924`。旧主实验/599失败原件未覆盖。
- 新traceB：TTFTmean+0.4826%、TPOTmean−6.6614%、E2Emean−2.0751%、吞吐约+0.05%；16项12过，TTFTP90+8.1818%、max+8.4468%、TPOTmean−6.6614%、P90−8.5465%未过。完整性问题复测通过不等于数值全过，不选择新旧最优混合。
- 新健康312样本0错误：45–87°C、中位86°C；忙时SM P05/P50/P95 1470/1740/1869.75MHz，确实观察到热/功率限制。thermal active111、power212，known各624是2原因位×312观察，并非样本数百分比。新证据不能量化旧误差归因；v6静态成本不逐时刻预测DVFS，不把全部差异甩给硬件。证据和结论在DELIVERY_VERIFICATION.md。
- 真机复测结束后再次确认GPU15MiB/0%/42°C，没有遗留本次vLLM工作。先前localhost8793只读预览仍保留，页面新增完整包下载入口；本地提供下载不等于外部公开发布。
- 当前已满足完整组织、可运行性、测试/结果交付和失败解释；剩余数值残差已如实列出，未作trace/A6000专用拟合。后续每回合仍翻阅本AGENTS与原Claude。


## 25. GitHub私有仓库上传（2026-09-24；新授权优先）

用户最新明确授权：“把模拟器，测试代码和对应结果，各种说明等各方面内容，整理好，放到我的github上……别开源，还是private仓库”。**本次创建私有仓库、commit、tag、push和上传private Release已获授权，覆盖上述历史“不提交/不推送”；仍禁止转public、公开Pages或向上游PR。**

- Windows GitHub CLI已认证用户kangyubo-cm。新建https://github.com/kangyubo-cm/tokensimHBF，API确认private=true/visibility=private。
- 不动原tokensim-hbf pending merge；独立维护副本/home/kyb/HBFidea/github/tokensimHBF。原完整交付包保留。
- 本地Git包含完整运行源码、模型硬件算子配置、测试/实验脚本、说明及可浏览结果，共7637跟踪文件，约495MB未压缩。120个大型输入/轨迹/日志在同仓库private Release中的原完整656MB包，artifacts/large-files.json列出每个路径/hash，restore_artifacts.py恢复而不覆盖源码。
- 新增GitHub README/AGENTS、恢复工具和4项边界测试（含既有文件/partial保护）；补setuptools==80.10.2，干净Python3.12 pip安装及4个smoke成功。实际恢复120个大文件并逐项验hash成功。证据在verification/github_delivery，原277/26/8等完整记录沿用，不重跑无关GPU。
- 主实验仍136/160、均值36/40过5%，残差与真机限制如实保留。
- 本地HEAD af4dbd3b94221331cf6217afcbe9823d55f249a6，annotated tag v2026.09.24-research。Windows Git进行push（WSL gnutls网络失败），Windows凭据通过命令级gh helper使用，没有输出或入库token。
- 上传进行中；具体未完成步骤见CODEX_TASK_STATE.md。最终完成后在本节追加远端HEAD和Release验证，不可把正在上传写成已完成。


### 第25节最终完成状态（替代以上上传中/临时方案）

- 已完成用户授权的GitHub私有交付：https://github.com/kangyubo-cm/tokensimHBF，再次读取API确认private=true、visibility=private、default_branch=main、has_pages=false。
- 私有研究Release已发布（prerelease，draft=false）：https://github.com/kangyubo-cm/tokensimHBF/releases/tag/v2026.09.24-research。三个资产均uploaded，size和GitHub服务端SHA256与本地完全一致。完整包655856993字节，SHA256=4f63f5c906732691061714c658e16b4a007fdbf3938cc285e2f7586242bbc3be。
- 最终采用源码/关键结果与配套数据分开的仓库布局：主分支有完整实现、配置、测试、文档及关键结果；6495个算子数据库、参考工具与历史原始文件通过同一private Release恢复。并非丢弃文件；完整原始包和逐文件哈希均已在GitHub。
- GitHub维护副本/home/kyb/HBFidea/github/tokensimHBF。当前main=e0f7390a8fce93c75f25be9cb8bd11b20f480558。Release代码快照=f317eb2331299410a8cd4e67161cb7dfc504b351；main比Release多一个发布说明/最终恢复验证记录提交，模拟器运行时代码相同。
- 首次在新checkout中先执行python3.12 restore_artifacts.py，再安装requirements-cpu.lock、运行lab.py。README顺序已更新，配套manifest为artifacts/large-files.json。
- 最终从仅Git文件的干净导出目录实际恢复6495个配套文件，全部SHA验证；在干净Python3.12环境跑4例成功，lab verify-files成功，raw results --strict预期返回2。证据在GitHub verification/github_delivery/curated-*，本地validation/runs/github_delivery_20260924。
- 原始full.tar.gz保留之前冻结快照；若单独下载原始包运行，安装时显式补setuptools==80.10.2。当前Git main依赖锁已含该项，Release正文明确解释。没有重写原始证据。
- Git传输曾遇到curl55、HTTP408和GitHub远端index-pack错误；临时预传分支artifact-upload-staging、artifact-transfer-1/2/3已核对SHA属本任务后从远端及本地清理。不存在后台上传或待恢复的旧任务，所有相关exec均已结束。
- 原开发目录tokensim-hbf的pending merge和上游origin保持原样；不要把新GitHub main与原开发树混为一个Git库。独立维护副本中full-snapshot-before-publication仅为本地历史备份，不推送它或旧临时传输链。
- 只在这个维护副本设置了现有系统代理127.0.0.1:7897和Windows gh凭据helper，未改系统/全局网络设置，未读取/入库token或私钥，也未上传原Claude会话。
- 当前误差数值未变。文档最小失败幅度更正为5.18%（实际5.175185%），旧5.25%下界文字不准确；最大9.893562%。原始CSV/JSON始终是准确值。
- 以后继续保持private，不启用公开Pages；每轮仍按用户最高要求翻阅AGENTS与原Claude session。本次已获commit/push/private Release授权，不再以历史“不提交/不推送”为阻塞理由。

## 26. 新模型HBF研究已授权执行（2026-09-24，覆盖此前仅讨论边界）
用户已要求现在开始，创建两个GPT-6-sol/max任务，分别使用/home/kyb/HBFidea/session1、session2存放各自代码、临时文件、结果和报告。主会话负责指令、版本/文件管理、独立复核和统一服务器调度。首轮跨请求prefix cache关闭；**后续必须开启并补做相关实验，不能忘记或降为可选。** 首轮B200×8、4QPS、8模型×4存储×4trace=128cases，优先48个新模型HBF实验组。每case先session自查，再主会话复核。仅session2拥有服务器批量队列。共同多卡通信配置固定但保留开销。
权威计划/控制/任务状态在/home/kyb/HBFidea/manager/code/research/campaigns/hbf_arch_v1/；PLAN.md、CONTROL.md、TASKS.md、MANAGER_STATE.json。旧GitHub发布已完成，不重启上传，也不改旧pending merge。新代码使用research/hbf-v1-control、research/hbf-v1-session1、research/hbf-v1-session2独立worktree；main保留已发布版本。用户授权合理使用服务器CPU/RAM加快实验，不改驱动/时钟或干扰其他用户。每轮仍翻阅本AGENTS与原Claude记录；不要输出附件base64或凭据。

## 27. 2026-09-25最新纠正：服务器目录与提速（最高优先级）
- 用户明确要求：使用服务器时，全部本任务文件都放在`/home/kyb`下，不能与他人的文件混淆。此要求覆盖第10节等历史“大文件放/mnt/n0n1/kyb”的旧规则。
- 当前服务器项目根统一为`/home/kyb/HBFidea`；campaign为`/home/kyb/HBFidea/campaigns/hbf_arch_v1`，CPU环境在`/home/kyb/HBFidea/envs`，临时和缓存也在该项目根下。不再将旧/mnt/n0n1/kyb用于新写入或当前运行环境。session2唯一负责迁移本次campaign；不移动其他用户或其他项目文件，不搬动活动输出，不把新目录做成指回旧目录的写入软链接。历史原始收据保留其原始内容，加迁移映射，不冒充新路径的新实验。
- 用户对配置与核对进度过慢不满意，明确要求fast。在准确前提下改为可运行模块整批交付、集中自查和主会话一次复核；已过且未变的检查复用，不逐个小patch反复核对/汇报，不扩展非必要保护/审计。
- 优先M4的A2/A3两种HBF路径×四trace共8个case，支持者先分批运行，其他模型并行补齐，不等所有128格齐备才启动。每个case仍由session先查、主会话再查，但用共用实现审核+批量配置/结果检查，不能把验证轮次当进展。
- 阻塞仅限会改变研究结论的模型/精度/容量/流量/时序/版本错误，以及不能解释的失败。附加指标暂缺可明确null/not_modeled并暂不用于比较，不让额外汇总或装饰性字段阻塞首批。不能虚构指标、静默替换模型或放松关键物理约束。
- 首轮prefix-off，后续prefix-on必做；两会话仍sol/max；Git私有、目录隔离和唯一服务器队列不变。

## 28. 2026-09-25最新用户授权：服务器扩并发、本机4核开发
用户要求更多服务器任务并发，覆盖旧20/24 worker上限；经理先扩大至40单线程worker，依据真实CPU/RSS/IO及总推进速度可评估48。26物理核/52逻辑线程，不能把SMT空闲当同量物理算力。单dispatcher、RAM192GB预算、home磁盘20GiB底线、他人任务不动、已启动case不重启等继续执行；旧科学approval保持冻结，CPU并发上限由新的操作批准补充覆盖。
服务器实验运行期间，两session持续实现后续代码，不等结果才开工。本机允许合计4核心简单测试：当前WSL session1用taskset CPU0,2，session2用CPU4,6，每进程OMP/BLAS单线程，各2执行位；主会话测试复用同一池。不修改WSL全局CPU配置，正式长trace保留服务器。两会话仍gpt-6-sol、thinking=max。当前分工、准确代码和执行状态以manager/code/research/campaigns/hbf_arch_v1/MANAGER_STATE.json、CONTROL.md、TASKS.md为准。

## 29. 2026-09-25最新范围收敛与50线程授权（最高优先级）
用户明确把研究重点收敛到HBF与新模型，当前正式范围采用8模型×4存储×4trace×B200/H100×prefix-off/on×一个节点总4QPS，共512格，完成运行、结果双重复核和分析交付后收尾。覆盖旧384基础格加QPS十档/96粗筛/缓冲扫描等必做要求；这些扩展不再自动执行。prefix-on/off都包含，H100同样各128，不能只做H100 off。已有QPS工具可封存，不能让它拖延正式配置。
用户最新授权服务器52逻辑线程只保留2个，目标最多50个单线程worker；旧40/24/20上限不再适用。保持192GB RAM预算、hostfree48GB和home20GiB底线。新worker初始4GB；成熟worker只有经实测RSS/高水位和余量复核后才释放永久初始占位，避免静态占位使资源闲置，不能绕过真实资源约束。唯一dispatcher仍session2，控制器替换保留原worker/PID/attempt/output/scientific commit。本机4核与两个sol/max任务保持，不另开任务。
已独立采样40worker：20秒各CPU推进约20秒、19条progress刷新、其余记录均约3分钟内，暂无卡死证据；但部分MoE模拟真实很慢。不能只凭进程存活声称进度正常，也不能把提高并发当作解决单case计算成本。后续保持数值/有限资源语义的CPU优化继续，冻结运行版本不热改不重启。

## 30. 2026-09-25最新要求：512格全部配置入队与自动产出优先
用户要求尽快准备全部128×4=512格实验配置与内容，排入唯一服务器队列自动进行、自动写结果和session自查，以减少三个任务的频繁询问与token消耗。可选CPU优化e6fe978封存，不插入本轮、不因此重绑任何科学版本。session1核心已交付，记录后等待明确实现问题；session2整批完成H100 off/on256和必要容量结果接口，不逐字段往返。全部入队后不持续唤醒两个工作任务，manager低频（约2小时）检查新完成/失败/资源异常并做批量独立结果复核；无变化保持安静。原50worker、512固定4QPS范围、每case双重结果复核与不动冻结输出约束不变。

## 31. 2026-09-25最新监看安排：每小时唤醒两任务各检查一次
用户在全部512格入队后明确要求主任务每1小时唤醒一次，让session1和session2检查进度、处理真实错误或收集结果。覆盖第30节的2小时/仅有问题才唤醒安排，仍不持续轮询或扩展可选工作。每轮manager只做一次紧凑队列/资源采样，保存manager/tmp/hourly_status_latest.json；两任务复用同一份新快照，session1检查模型/数值异常线索及新结果内容，session2检查队列/资源/输出和收集新完成结果，避免重复SSH/重复测试。无新完成或异常时各写一条简短状态并结束本轮，不修没证据的问题。真实错误仍要自查+manager复核，冻结版本不热改、不重启既有worker；正式总数仍512，不增加QPS或可选CPU工作。

## 32. 2026-09-25最新要求：分析慢因，继续轻量监管，减少唤醒
用户最新要求分析为何缓慢，然后继续监管，不频繁唤醒。本轮只复用既有剖析和进度快照做诊断，不新增基准、优化或重启。保留主任务每小时一次轻量检查，取消每轮机械唤醒两个工作任务；只有真实失败、进度停滞、资源压力或新完整结果需要处理时，才唤醒对应任务。两次相隔约35.6分钟的快照中，50/50进程的事件数与模拟时间均前进；现有证据指向大量逐层/逐rank/物理页/缓存事件的Python CPU计算与计数开销，而非卡死或磁盘I/O等待。512全矩阵的计划工作量约3452万请求、139亿输出token需求（未扣容量预检，不等同独立调度步数）；完整trace与HBF重路径优先使首批耗时长。局部CPU候选仅1.22–1.48倍，仍封存，不插入冻结实验。

## 33. 2026-09-25最新硬期限：三天，紧急核查异常慢因
用户质疑数百天预测是否程序出错，并明确最多三天。以72小时内完成为硬目标（内部保守截止2026-09-28 18:00北京时间），当前重新打开针对严重实际性能问题的有界诊断/必要修复，不再仅被动监管；不能把此前少量虚拟时间的线性外推当可靠全矩阵工期，也不能未经测量承诺三天一定完成。session1负责真正最慢M5/M6 A3/H3核心热点，必须对照冻结运行版本（M6为60e6482），不能只测A2小例；session2负责实际进度口径、writer/结果自查/事件放大与队列证据。两任务sol/max，仍本机4核/服务器唯一队列和50上限。优先查重复计算、复杂度异常、事件/统计开销和真实执行错误。
模型、四完整trace、请求长度、QPS及512范围不得为凑期限静默修改；既有worker/输出先保留，不热改或重启。先形成有代表吞吐证据与数值对照的具体加速/迁移方案，再判断是否可满足三天；若无法同时满足范围与期限，应尽早明确报告并给可审阅取舍，而非等三天后才告知失败。

第33节进展：2026-09-25紧急CPU候选23f272c已在manager集中集成并独立复核，包括压缩KV二级索引、counter快照只序列化一次、校验器仅读取实际检查列且Arrow检查全部counter行、真实请求/权威output计数与finalizing/validating阶段。没有改变物理模型或trace；尚未部署服务器，原50worker仍运行旧冻结版本。M5/M6冻结B8对照分别约5.2/23.1倍局部decode提速，但修复后的大batch仍只有约37/16 output token每本机CPU秒，不能推成整个512的加速或三天保证。首个M4 A3 traceB engine已成功172800请求、15833228输出，58871.8秒wall，旧进程仍在结果自查，未作manager最终验收。详细证据manager/code/research/campaigns/hbf_arch_v1/reviews/URGENT_CPU_ONLY_INTEGRATED_REVIEW.json。session2准备只替换尚未开始任务的准确迁移方案，不自动执行。已向用户澄清是否接受保留512组合但改代表性窗口；未收到答复前不得改变完整trace范围。

## 正式结果校验的超时误判已修复并上线
唯一controller已从5708/PID520164受控替换为a1ff9f6b97ac20966b8799f28326dbc1941c63b2/PID838963/start114617985。只改监管：正式worker总龄超过24h且事件progress过旧时发布stale_worker_alerts交manager核查，不再自动TERM/KILL；pilot时限行为保持。不能把CPU活跃等同成功，告警仍需按实际阶段处理。session2执行后manager独立核对，原50worker的PID/start/UID/attempt/output/code/lease全部保留，0信号/0重启，registry b02e0...不变；证据reviews/FORMAL_WATCHDOG_HANDOFF_LIVE_REVIEW.json。
这不是CPU科学候选23f272c的部署，也没有迁移462待启动格或缩短trace。M4完整engine结果继续旧校验流程。预留约197GB超过192GB准入预算时继续暂停新增，实际可用RAM约92GB，不能抬预算或杀现有进程。

## 34. 最新用户要求：四波自主运行，不再消耗GPT定时监管额度
用户要求服务器程序自动推进、校验和收集结果，按每波128组织：H100 prefix-off → H100 prefix-on → B200 prefix-off → B200 prefix-on。覆盖此前B200优先顺序。原已启动50个B200任务保留，腾出的槽先H100；不能为重排而杀/重跑已有任务。四完整trace、8模型、4存储、节点4QPS与512总范围保持，不执行未同意的抽样。时间有限时优先交付H100完整波次及已完成结果，不把抽样澄清当自主部署阻塞。
本轮经理一次审阅全部科学版本/配置与自主程序；每case之后由程序执行独立第二次检查，必须标automated_independent_review，不冒充GPT逐例人工审阅。失败/不完整/容量不可行明确区分，性能null规则保持，机器检查通过不等于科学模型已真机校准。程序自动写四波progress、机器可读结果/校验收据、汇总与使用说明，不调用任何LLM/API。唯一dispatcher、max50、RAM192GB、hostfree48GB、home20GiB、全路径/home/kyb和保留冻结输出规则不变；监督程序可恢复控制器，不能偷偷重复case或热改worker。
session1做独立autonomous_results.py复核/收集/报告模块；session2完成六冻结来源CPU最小回补、精确待启动迁移与四波自主controller/supervisor部署；经理集中验收与管理当前入口。自主运行真实接管并确认可靠后，暂停本线程GPT heartbeat，两个工作任务结束等待，以省额度；不要求用户之后继续用GPT才能推进实验。已有采样问题未获回答且不阻塞该方案。

## 35. 最新明确答复：三天后继续，直到512格全部结束
用户对三天截止策略明确选择“继续自动运行，直到512格全部结束”。覆盖此前未答复时三天停新增的可逆默认与旧硬期限的停止含义。生产新增任务截止设为null/disabled，按H100 off/on→B200 off/on四波推进全部512；失败、不完整和容量受限仍单列，不能伪装性能成功，不自动重启/重复失败case。可以保留用户手动暂停新增/继续入口。程序接管验收后暂停GPT heartbeat，不需要GPT留到512完成；数据与详细分析留给之后。

## 36. 用户要求立即停止GPT推进以节省额度
用户再次明确：要程序自动推进，不要主任务和两个session持续推进，额度将耗尽。本轮已通过app工具暂停tokensimhbf与tokensimhbf-40，实际TOML均PAUSED；已向两个工作任务发出立即结束、不再检查/开发/轮询指令。现有服务器worker不停止。最新现场512逻辑格=2执行器自查成功、50运行、460待运行；全局新增仍paused_by_operator，prefix-on256仍持hold，完整无GPT接管尚未完成，不能对用户说全部自动化已正常运行。新1bd controller PID977882；off已迁移，registry39efb4ae5d1bf48d949d0e89626121ed3d55da9326891ddec49c3c60ba44775d。supervisor service inactive。两完成M4A3结果被旧自动复核器因冗余identity.code_commit字段误拒；S1修复bbb90a3已交付未部署，无原始数据删除。下一步只在用户明确新的执行指令后恢复GPT工作，不自动唤醒。

## 37. 最新纠正及最终交付：512格由程序自主推进
用户澄清此前不是让任务停在未部署状态，而是要求完成“只需等待”的自动脚本。本轮由主任务单独完成接管，没有重启其他GPT会话。当前全部512格精确绑定并登记，四波各128：H100 off→H100 on→B200 off→B200 on；所有临时hold清空，新增准入open，无日期截止。已启动B200保留，空位先H100。
控制器1bd/PID977882；常驻监督+修正后的独立复核版本2d6c23ce2b6f2443209a5c05671a9c0f4d84c587，systemd用户服务hbf-arch-autonomous.service已active/enabled，kyb linger=yes；不依赖SSH会话或Codex存活。最终registry b684a4eadf8dd04847ffa50f710f460f3e1889493df8e511ed5809f583a2aa6b，最终inventory SHA4779e07bb8110750f9baad297dba02cee6b5cf50aa50a44ec3a11d225932279b。首次真实自动二查2格通过、0拒绝，50运行、460排队；旧身份冗余字段误拒已修正并实测，不改原始实验结果。
本机独立归档任务tokensimHBF-LocalArchive已安装（登录启动、5分钟恢复、单实例），完整复制并校验后才释放服务器4大表，保留请求表和元数据；只考虑WSL/Windows D盘较小空余并预留20GiB。桌面有查看进度与实验结果快捷方式，说明D:\HBFidea\自动实验\使用说明.md。电脑须开机登录联网才能本地归档；服务器模拟独立运行，低盘/资源不足会暂停新增并保留证据。
两个Codex heartbeat tokensimhbf、tokensimhbf-40均保持PAUSED；两个工作会话停止，无需任何GPT继续逐case推进。实验结束/失败/容量受限由机器报告，不能把未完成或容量失败当性能成功。不得因为还有460待跑就擅自恢复GPT定时监管。以后用户问进度可运行已有无LLM查看脚本，不重新造审批/调度链。

## 38. 2026-09-26最新纠正：原第三波改为第一波，其他波自动接续
用户明确“只是调整一下顺序，不是让你停下来其他的波”，即原第三波B200 prefix-off提到最前，全部512格继续。当前顺序：B200 off128 → H100 off128 → H100 on128 → B200 on128。每波待运行和运行/校验任务全部结束后自动进入下一波；此前已启动1格H100继续运行，不杀、不暂停、不重启。禁止恢复上轮误解的其他384格长期hold或完成后等用户再放行。
误解期间临时384个新增hold已全部撤销；暂停进程代码未部署，未发送任何worker信号。当前控制与收集版本54bee8a64790fefa0e64822a2afb917630b9fa77，唯一dispatcher PID1208123，supervisor PID1208104，服务active、准入open、hold0，50原worker身份/attempt/output/科学版本保持。25项调度/自动结果/监督检查通过，现场复核见manager/code/research/campaigns/hbf_arch_v1/reviews/WAVE_REORDER_20260926_LIVE.json。
已核对全部459个尚未启动的case均绑定已批准的6种CPU提速版本；当前B200 off排队76格同样全部使用提速版。已运行50格保留当前版本及进度，不把它们描述成全部已加速。科学registry和512格配置未改。进度页已改显示顺序与波次编号（原第三波现标第一波），自动归档与无GPT推进继续，两个GPT heartbeat保持停止。现场快照3复核通过、50运行、459待运行；B200 off为3/49/76，H100 off为0/1/127。

## 39. 2026-09-26用户授权：检查49个运行B200，低进度切换提速版
用户明确要求“如果进度很低立马停止并切换到提速版本，但是如果进度接近一半就继续，不要干涉”。该授权仅覆盖此轮核实为低进度的运行任务，替代此前这些任务禁止重启的约束；不能推广为自动反复重启其他任务。
49格旧版未记录实时完成计数，按每格完整trace和progress最大事件时间计算已到达请求/对应输出需求的严格完成比例上限。两上限均<25%的45格已在发送信号前重新核实，随后SIGTERM并留10秒收尾，仍在运行的39格定向结束；5个其他原进程（4个B200+1个H100）身份/attempt/output完全保留。四个B200保留项为M4 A2 thinking、M4 A3 coder、M1 A2 thinking、M3 A2 thinking；较高上限不声称为实际完成率。旧输出保留，旧队列身份标superseded_cpu_upgrade，不能混进当前失败/成功数。
45格以各自冻结科学版本为基础做CPU最小回补，包含writer/checker/progress；M5/M6另回补已验证压缩KV索引。新增5种版本9968a4d2/50131c7c/45eae0e6/d7c5e1df/7b0388d2，A0复用84532dbe；5组共50项写入/校验测试通过，已过原冻结源数值等价证据复用。每格完整物理/流量字段及绑定文件SHA保持；只换代码与准确身份，不缩trace。
B200 on128配对身份同步重绑，保持原已加速on代码733fd5a5及prefix科学策略。新当前512 inventory registry=04d602e4ccd388d67c2751c2371aa4d4c197e7aab6e2d50af0187d93b92143a2，raw SHA=31cd6258d20f3d2c7443852e59079ea13acd2c661407e0b06b4565e58c42a05b。服务重新接管，dispatcher PID1361485/start117100223，supervisor PID1359931；控制代码仍54bee8a，旧顺序B200off→H100off→H100on→B200on保持。现场首轮39运行/470排队/3完成，45替换中34运行11等待内存名额；自动collector exit0，告警和当前失败均0，4个B200+1个H100保持。后续自动补位，不需要GPT轮询。
完整逐项报告在D:\HBFidea\自动实验\运行实验进度与切换记录-20260926.md及同名CSV；经理证据reviews/low_progress_restart_20260926；服务器报告reports/cpu_restart_20260926。现有自主归档和两个GPT heartbeat停止状态不变。

## 40. 2026-09-26路由复用已补齐，QPS先讨论
用户明确要求补齐路由复用，随后澄清希望讨论调整QPS。M1/M2冻结源50131c7c已精确回补既有5f6464b单步不可变路由共享实现，候选3e9b3cfb073a4cdbd3df0b617a0dd3da901fc7fa；9项针对性测试通过。实际engine动态步对照：M1/A2 prefill1.22倍、decode1.17倍；M2/A2 1.12/1.23倍；M2/A3 1.67/3.49倍。三组各prefill+连续3decode的模拟延迟、资源事件、计数、缓存状态序列化SHA完全一致。单步形状测量，不代表整trace加速。
候选已提交私有分支research/hbf-route-reuse-501，并在服务器releases中准备干净版本；未更改manifest/队列/运行worker，没有热改或再次重启。当前QPS继续4，既有自动程序继续。用户正在讨论是否调整QPS，先定方案，再集中安排必要的准确版本/配对绑定和切换，避免因版本与QPS连续重跑。不能把已准备版本写成运行中已生效。
证据research/campaigns/hbf_arch_v1/reviews/route_reuse_20260926；用户报告D:\HBFidea\自动实验\路由复用修复与QPS讨论.md。QPS短段比较仅是讨论建议，未获批准新增扫描；不自动恢复旧十档QPS范围或GPT监看。

## 41. 2026-09-26用户批准的1/4/8 QPS短段诊断已完成
用户同意先做少量短段对照。已在本机CPU4/6各单线程完成M4/A2、M2/A3×1/4/8共6个非正式诊断，均使用已修路由版本3e9b3cf，不改变服务器运行和512正式范围。固定traceB原始3600秒后连续8请求，3791输入/634输出token，三档仅按比例缩放到达间隔；6格均8/8完成、634输出守恒。
M4/A2三个QPS都batch1、634步、CPU约11.3秒。M2/A3：QPS1/4/8的CPU分别78.78/68.27/61.51秒，平均decode batch1.27/1.64/2.20；4→8仅减少约9.9%CPU时间，模拟E2E增加约2.1%。所有waiting样本0，没有覆盖过载/稳态。该冷启动短片段采用轻量日志，不是完整trace性能或总工期预测。建议保留正式4 QPS；未授权自动修改QPS、扩展扫描或据此重新启动当前任务。
证据reviews/qps_short_20260926；用户报告D:\HBFidea\自动实验\QPS短段对照结果-20260926.md和CSV。现有512队列继续自动运行，路由补丁仍准备状态，尚未切换运行worker；GPT heartbeat仍停止。

## 42. 2026-09-27最新任务：HBF × Hybrid Attention分层基础，覆盖旧大实验推进

用户明确“先不要急着发明新mechanism，也不要启动旧的128-case大实验”。本轮目标是HBF器件解剖＋Kimi K3/Qwen3.8数据流与交接基础；不是旧TokenSim hbf分支，不是把HBF作为SSD/HBM替代品。旧512、代表性窗口及exploration扩展不再自动启动。本轮通过现有admission_control暂停服务器新增准入；已有49个旧worker在切换时保留，未杀/重启/热改。两个GPT heartbeat、session1/session2继续停止，不重启轮询。

在`manager/code`新建分支`research/hbf-micro-foundation`，基线9f937b9517d8f877f84d4bf3210dc4fc350b29f0，保留既有提交。新增独立`hbf_micro/`标准库原型，未改TokenSim核心：逻辑MemoryOp无physical plane；StateRef/HandoffBundle覆盖同token边界全部层/shard；物理page/block/plane/die/stack、per-plane page/cache register、read/program/blockerase、内部/base/PHY/package排队路径、naive/striped映射、out-of-place写/RMW、blockinggreedy GC与逐block wear。前台host字节、page program、GC copy及三种WAF分开；未知参数null/not_modeled，page-cache复制时延缺失拒绝执行，测试的零时延是显式理想化对照。

文档入口`manager/code/hbf_micro/README.md`，完整审计、接口、Phase A A00–A12匹配消融、Phase B primitive/handoff定义、来源注册及假设表俱在。读了已批准方案、README、design-review、choosing-a-simulator、纠误档案、roadmap/FlashAccel/HBFlex/K3/Qwen3.8原PDF相关章节与图。关键纠正：roadmap p24/25的Type编号标题/图注矛盾，使用per_die/base_die语义名称；HBM接口不是统一UCIe；K3 MLA为NoPE，69KDA+24MLA；QSA r4只压indexer keys，不能缩coreKV；KDA/GDN prefill最终固定S/conv不等于传统tokenKV；层间主要传activation，P/D交接需所有state/globalcache在同B。

本机CPU4/6最终33项不变量/接口测试通过，证据`research/hbf_micro_v1/evidence`。toyGC仅2次写，8KiB host、20KiB物理program、1erase、WAF2.5，不是实测校准或正式实验。FlashAccel/HBFlex完整baseline、后台GC、wearleveling、lightpreprocessing、真实K3/Qwencheckpoint/kernel流量、寿命天数、service model拟合与系统接入尚未完成，明确not_modeled/planned；不得包装成新机制或已验证的新硬件预测。checkpoint为`research/hbf_micro_v1/STATE.md`；当前第一阶段七项交付完成，后续按该基础推进，不能恢复历史大矩阵为默认任务。

## 43. 2026-09-27第二阶段交付及HBFSim参考（当前最高范围）

用户要求3reference policy、micro-sweep→service table、Kimi K3/Qwen3.8原语、tokensimHBF快速后端、held-out验证、完整case CPU剖析、13/20/26/32/40/52单线程worker scaling，最后只生成不执行32格。又提供HBFsim.pdf，要求吸收其细粒度建模参考。此范围覆盖旧大矩阵推进；不发明新mechanism。
用户明确批准保留输出并停止旧实验/补位程序。已禁用hbf-window-v2.service及hbf-arch-autonomous.service，停止19旧worker（13在TERM10秒后KILL）；原始输出保留。新诊断控制程序正常完成，不持续占用服务器。GPT heartbeat和两工作会话保持停止；无新agent/工作会话。

交付在`manager/code/research/hbf_micro_v2`，源码`hbf_micro/`，入口REPORT.md。当前naive/flashaccel_like/hbflex_like是明确子集reference，不是论文完整复刻；全trace主循环仅调用聚合快模型，不逐page调用micro。修复了本项目micro新代码的多依赖等待者指数增长；prefix-off fast路径复用释放块对象，默认旧分配顺序保持。新标准输出保留fast/GC统计，不支持的MoE细分用null。
官方Kimi source锁f831ab66814297da540d832a5235f8e904f29d06，Qwen锁de4b8e4d43b917e7706784d8bb445c9af86a3540。纠正上一阶段NoPE推断：K3代码仍有64维unrotated shared key，压缩布局512+64=576。Qwen key/value heads分别16/48，coreKV不/4；index/tail和4-slot conv显式记账。新模型GPU成本为分析式参考，不继承A6000旧误差。实际router/QSA地址、精确kernel tiling/workspace、thermal/retention等仍有not_modeled。

32,400微场景＋45次program-wave断点测量。最终新留出240项平均3.36%、P90 8.74%、最大81.04%、24项>10%；大传输54项平均0.947%、最大4.880%、0项>10%。全部相对本detailed micro，不是真实HBF误差。最大误差由单一skew同时改变foreground与background locality/write alias链产生；已保存控制诊断，不能隐去。当前完整诊断只使用queue0串行layer参考，不证明异步混合队列已验证。

完整traceA/Qwen3.8/HBFdirect/8B200TP8/4QPS诊断：43058请求、100382715输入、18535289输出token数量、77371步全部完成；优化前后上述数量与虚拟结束时刻255076.77358105866s完全一致。模拟循环221.247→214.611秒，峰值RSS4.283→1.719GiB（降59.9%），step日志0。虚拟时间约93%由victim=.25、copy资源等粗GC假设支配，不能作为真实HBF性能结论。
最终双轮稳态CPU测试所有worker为1OS线程，13/20/26/32/40/52全测；按全机调度步/s中位数自动建议32（12871.68步/s）。26–40接近平台，32/40区间重叠，非所有模型唯一最优。旧固定任务排空/带TMonitor的测试已单列，不用其26建议替代最终结果。RAM192GiB、hostfree48GiB、磁盘20GiB底线保留。

61项针对性测试通过，另标准CLI4请求导出通过。正式32配置为2模型×4存储×4完整官方trace，8B200TP8、节点4QPS、prefixoff。4个KimiHBM-only在当前账本下预期容量失败，性能不能算成功。**正式执行0，主会话暂不放行**：混合locality失败域、长期GC/缓冲/工作区与GPU时序假设需要先核对。

HBFSim评估文档在docs/HBFSim参考评估.md，Windows镜像D:\HBFidea\研究设计\hbf_micro_第二阶段。读了用户PDFv2及SlugLab/HBFSim源码2a9d62323f464cdb16b8c85d1a5d31ce1c020f81。可借鉴MQSim媒体层、detailed/fast双路径、locality bucket、issue/consumer区分、媒体/接口字节和热可靠性闭环。其0.152%是注入增量误差；vmem/SSD主机曲线不是片内HBF；有限注册访问覆盖不等于全模型HBF校准。未部署其GPU注入器或新增热实验。

## 44. 2026-09-27 最新授权：恢复原P1静态基线32+16，替代第二阶段机制推进

用户明确暂停FlashAccel/HBFlex mechanism继续实现，保留代码但正式禁用flashaccel_like/hbflex_like。当前只用原批准M1 Qwen3.5-35B FP8(TP2DP4)、M2 Qwen3.5-397B FP8(TP8DP1)、M3 Kimi-Linear-48B BF16(TP2DP4)、M4 GDN2-1.3B纯线性(TP1DP8)，各A2 HBF-SRAM/A3 H3×四完整官方trace，共32；B200八卡、节点4QPS、prefix-off、原精度/state/KV/fabric、完整输入输出。8个128请求烟测全通过后立即自动启动32，无需额外人工批准；32全部完成且无系统性错误后自动追加原M5/M6 A2/A3四trace16。暂不跑HBM/SSD/H100/prefix-on/QPS扫描，不恢复旧128/512队列，不适配K3/Qwen3.8，不发明机制。

新独立入口research/hbf_campaign/static_p1，服务器根/home/kyb/HBFidea/campaigns/hbf_p1_static_v1，唯一hbf-static-p1.service。目标32单进程单线程worker，OMP/MKL/OpenBLAS/NumExpr=1，RAM192GiB、hostfree48GiB、home20GiB底线。新manifest48含首批32和条件后续16；队列8smoke→32→16，自动逐case结果复核，失败保留并继续其余当前批次；首批存在失败时保守阻止16扩展。GPT heartbeat及session1/session2不恢复。

保留原模型/cluster/memory profile SHA和原analytical GPU/operator及有限cache/state/KV/expert账本；使用已有原参数bulk/idle/periodic访存计算和有界memo，显式static queue0方向分组。没有套用第二阶段64GB/s的service table（与原488/27.2GB/s参数不同），没有调用其81% mixed-locality失败区，也没有逐page调用hbf_micro。GC latency/reclamation不建模，GC WAF/寿命/null；记录逻辑写、物理page写、请求释放的逻辑对象失效和near-cache removal，后两者不是物理FTL失效。原synthetic round-robin为静态分析代理，不能声称真实FTL布局。

正式日志只保存每request、10模拟秒的dynamic-batch/operator/memory-link/counter窗口及最终各rank账本；无完整step/token×layer×page输出。窗口按step起点归属，跨窗step不虚构逐时刻归属。原M1/M2 ledger仅既有expert tile上限1字节舍入修正，原approved ledger随仓库保存，state/KV/weight总量不变。启动导入顺序错误已修复，失败烟测单独保存在history，不冒充结果。当前已启动8个烟测，正式32需实际8/8通过才入队；最终状态以服务器progress.json/queue_state.json和本轮STATE.md为准。

44节启动更新：有效worker提交99a65e23，隔离旧Arrow日志依赖后保持1OS线程。M4/A2、M4/A3的128请求烟测已自动复核通过，其余6运行，正式尚未起跑。全部过程由服务器程序自行推进，无GPT heartbeat。

## 45. 2026-09-27 用户取消M2，立即补入M5/M6（覆盖44节批次等待条件）

最新直接指令：“M2直接不做了，没必要，反正有M1同类模型，可以撤掉然后换成后边的实验”。因此M2八个正式case已取消，部分输出保留为cancelled_by_user，不能计作性能成功；M2已通过的历史smoke不删除。保留M1/M3/M4原24个worker的PID、输入、代码与输出，腾出8名额立即补M5/M6，各先4项；后续剩余8项按空位继续自动派发。有效正式范围现为M1/M3/M4/M5/M6×A2/A3×四完整trace=40，不再等待旧“32全部完成后追加16”门禁。

唯一队列仍hbf-static-p1.service，最多32单线程。科学worker代码仍99a65e23de1a340fd4a2ef69ef70764a746d80a6，模型/profile/trace/GC口径均不变；仅调度器升级57108bfe1268c96f6b681f4cdf24329763f509fa。原manifest48保持冻结，queue_override.json作为绑定原manifest SHA的范围修订，排除M2并提前释放原batch2。阶段formal_active，旧输出目录formal32/followup16保留名称，不代表当前仍有32+16个有效case。取消、原控制状态与服务定义保存在amendments/drop_m2_20260927T043839Z，未删除其他实验或重启24个保留worker。

4个队列范围测试通过：有效40、M5/M6即时可选、取消项不阻塞结束、保留原worker键避免重复启动、非法优先级拒绝和旧选择兼容。首批新补位顺序为M5/M6×A2/A3×traceA/traceB共8；随后coder/thinking共8。每个完整结果照常自动复核，失败保留并继续其他有效case。GPT heartbeat及两个工作会话不恢复。

## 46. 2026-09-27 用户追加A1 GPU-HBM-SSD对照20项，当前有效60

用户明确要求追加原GPU-HBM-SSD组，模型仍M1/M3/M4/M5/M6，配置后自动入队等待。此要求覆盖44/45节暂不SSD的旧范围。新增5模型×A1×四完整官方trace=20，当前有效总数60（40个A2/A3+20个A1），M2仍取消。沿用八卡B200、各模型原TP/DP/精度/state/KV账本、节点4QPS、prefix-off、完整输入输出、common fabric。原40优先顺序保持，新增20排41–60，随空位自动执行；总并发仍32，不另起dispatcher/GPT任务。

A1完整复用已批准a1_32case_411dd43_cpu_8a27e150中的具体A1行，不能误选同文件A2/A3占位行。模型、device、cluster、memory profile及ledger哈希与原批准记录一致；20个配对配置核查通过。每GPU为原生180GiB HBM＋4块CM7-V E3.S 3.2TB SSD，总12.8TB标称，经四条x4汇聚PCIe5 x16，四盘顺序上限56/27GB/s，共享上行有效约56.7138GB/s，HBM阵列8TB/s单独收费；无免费hostDRAM缓存。SSD QD1 80/40us、mixed IOPS及中间小IO曲线是已标D级研究假设，不是真机校准；SSD内部NAND/GC/WAF/寿命未建模，physical_page计数仅为页对齐SSD接口IO。A1原180GiB与A3研究HBM192GiB不同，不能将架构比较所有差异都归因于链路。

新冻结release/控制器4db010287e4f24ecf4c99fdd4ca759577a2b6068，TokenSim模拟核心相对旧99a65e23无差异，只新增A1入口检查/输出标签及队列追加和按case选择冻结release。已有40项继续99a65e23，新增20项用4db0102；不能热改已有运行。原manifest48不改，新增manifest在server additions/ssd20_4db010287e4f24ecf4c99fdd4ca759577a2b6068/manifest.json，通过queue_override.additional_manifests绑定SHA，追加有效case集合60。A1结果写results/ssd20，其余旧目录保留。

开启与正式一致的static queue0/lazy/periodic设置后，8项SSD路径/IOPS/PCIe/HBM/回写/冷路径测试通过；5项队列范围测试通过（含新增20、保留旧40顺序、重复/篡改拒绝）。只短暂停唯一调度器以加载新范围，32个既有worker PID/输出保持，备份amendments/append_ssd20_20260927T045609Z。无新机制、无新GPU/QPS/prefix范围。

## 47. 2026-09-27 服务器44并发＋本机4核，仅原HBF的M5/M6剩余8项交本机

最新用户要求先运行新增SSD中的M1/M3/M4四trace共12，在服务器原32基础上并发44；检查时原32均未完成，因此用户授权本机贡献4核心。已明确追问区分两组M5/M6等待项，用户回复“仅原HBF的8项”。**本机仅负责M5/M6×A2/A3×coder/thinking=8；新增SSD中M5/M6的8项仍留服务器等待，不能混淆。** 有效总范围仍60，不增加模型/trace/QPS/prefix范围。

服务器唯一主队列hbf-static-p1.service上限44，已实际启动原32＋A1(M1/M3/M4×四trace)12，保留全部已有PID/输出。新controller cf3552dbe71fb5e18df6513a53773fcbe0a27799，override.target_workers=44；RAM192GiB/hostfree48GiB/disk20GiB底线保留。队列execution_hosts将原HBF剩余8明确归local_wsl，服务器跳过它们，防止重复派发；其余仍服务器。

本机WSL根/home/kyb/HBFidea/session2/results/local_hbf8_v1，hbf-local-hbf8.service＋hbf-local-export.service。最多4单线程worker，全部限定CPU affinity0,2,4,6；OMP/MKL/OpenBLAS/NumExpr=1，不改WSL全局设置。实际WSL总RAM约23GiB，M6服务器单项已6–8GiB，所以本机RAM预算16GiB、hostfree4GiB；M5初始占位4GiB、M6占位12GiB，M6通常只能1项并发（可与末个M5同跑），不能为凑4worker造成OOM。本机先启动M5的4个A2/A3×coder/thinking，M6的4个等待资源自动接续。CPU4核是上限，不是保证高内存M6四项一起跑。

本机使用与服务器原HBF**相同commit99a65e23、完全相同case文件字节和完整trace SHA**。在WSL镜像相同release/plan绝对路径，不修改科学配置；仅结果写本机根及单独记录executor_environment（Python3.12.10，本机wall时间与服务器不混比）。模型虚拟GPU仍8B200，电脑只执行CPU模拟。对应release/home/kyb/HBFidea/campaigns/hbf_p1_static_v1/releases/99a65e23...独立冻结clone；plans引用本项目session2已校验完整文件。

本机每60秒上传进度，完整结果压缩校验后自动回传到server external_results/<case>，服务器独立postcheck并纳入全局60结果。全局队列由服务器单写，本机只写进度/结果mailbox；server entry状态assigned_local/running_external/collecting_external/reviewed，外端PID不当服务器PID使用。断网时本机结果保留、传输重试；需要电脑保持开机、不休眠及WSL运行。GPT heartbeat/两工作会话仍不启用。

6个调度/外端归属测试及1个归档哈希绑定＋结果复核链路测试通过。2026-09-27 05:49UTC实查：server44 running、local4 M5 running（1线程、affinity0,2,4,6且步/token增长）、local4 M6 waiting；SSD M5/M6仍server8 waiting；无错误。server available约103GiB，local约16GiB。当前改动只调度/归档，没有重启实验worker或改模拟器科学核心。

## 48. 2026-09-27 最新：服务器48并发，启动SSD组M5四trace

用户明确“服务器上再加四个线程，跑SSD组的M5”。服务器上限从44调为48，优先新增M5×A1×traceA/traceB/coder/thinking四项。原44个worker PID/输出保留；本机仅原HBF M5/M6待跑8的归属和4核限制不变。有效60仍不变；SSD组M6四项继续服务器排队。唯一controller仍cf3552d，无科学代码或输入/模型配置变化。

RAM192GiB、hostfree48GiB、disk20GiB底线不变。原固定3GiB初始占位将新增四项估为192GiB边缘；对运行>=900秒且progress新鲜<90秒的成熟worker，按实际VmHWM峰值×1.25更新占位，同时保留现有动态RSS×1.25检查。新增四项仍各3GiB初始占位；更新后约171.74GiB，主机可用约101GiB，满足准入，不是放宽RAM限制。记录在server amendments/server48_m5ssd_20260927T055839Z，含原状态、原44PID和逐项峰值测量。

## 49. 2026-09-27 M1/M3最高优先与CPU瓶颈诊断

最新用户：所有M1/M3实验首要，M5/M6可以慢跑；询问52核/192GB/2.6GHz新服务器与软件复杂度原因。已查现机Gold5320是26物理/52逻辑，负载频率约2.8GHz。六个固定核心步cProfile诊断揭示访存/状态/资源记账Python循环占该诊断核心调用约86–96%，非全trace比例。M1/A2仅1prefill+8decode、batch8就约506万函数调用，说明已有缓存仍留大量逐层/专家/KV循环。KV逐decode遍历已有tile带随context增长的CPU成本。

3轮同物理核SMT对照：M1/A2独占2.582s、共享4.309s（1.67×）；M3/A3独占0.536s、共享0.935s（1.74×）。输入/虚拟延迟/资源计数SHA均一致。短探针不等于整trace加速，cProfile绝对耗时有开销，不能用累计百分比重复相加。诊断结束恢复原亲和后，再按用户优先级落实持久CPU池：M1/M3的24个server case获20物理核心池（逻辑0–19,26–45），其余24个M4/M5/M6 case用6物理核心池（20–25,46–51）；48进程/PID/输出均保留，没有重启/暂停正式case。controller e5a2a17b10b328109379659fe9e4c12577b9548f按host_cpu_priority自动应用，优先任务少于20时自动归还不用的核心；enabled=false可恢复全部核心。逻辑CPU利用率下降不等于物理核心闲置，当前目标是优先M1/M3单项推进。

local原HBF8/4核分工不变；科学worker99a65e23和SSD4db0102不变；未上线新的CPU核心算法优化。下一步优化应针对静态布局复用、连续访问批量记账、减少Python对象/调用，必须保持状态/LRU/容量/读写时序等价。新机型号与物理/逻辑核信息已询问，尚未得到；未连接/部署新机。192GB需按M6真实RSS而非3GB假定排并发。
证据research/campaigns/hbf_p1_static_v1/diagnostics/cpu_priority_20260927/{probe.py,evidence.json,REPORT.md}，Windows报告D:/HBFidea/自动实验/M1-M3_CPU瓶颈与优先调度.md。server修改备份amendments/m1m3_cpu_priority_20260927T072014Z；07:22UTC确认24priority+24background，均匹配目标亲和，无失败。

## 50. 2026-09-27 用户要求实现M1/M3 CPU优化：已实现、验证并启动替代版本

最新用户要求汇报进度、判断EPYC7K62是否必要，并明确实施静态布局预计算、批量KV/权重计数、紧凑数组/编译热点。已完成科学版本76ad286f42b6fb27a80105d2521a89c75df63c22：共享不可变层/权重/专家布局，C有序LRU缓存阶段、dirty回写计数、resident-onlyKV批处理+miss回退、cachedprimary连续计数数组/时序更新、bit-identicaltop-k采样、boundedCPUembeddingseedmemo、slottedCacheEntry、primaryeffect缓存上限。原Python慢路径保留，不改物理GPU/HBF/SSD模型或引入新机制；不启用模型prefixcache。

新8不变量本机与serverCPython3.10通过。18对核心步＋6对官方traceA前4条完整请求共48执行科学比较均通过；整数/路由精确，浮点rel1e-9/abs1e-12，实际LRU/脏写回/容量/字节/请求时序均比较。短核心步1.15–1.50×；完整请求短回放M1 A1/A2/A3为1.306/1.102/1.291×，M3为1.319/1.124/1.277×。不能冒充全trace倍率或真实HBF误差。

为实际加速，22个低进度M1/M3case已生成新的-cpu-native-v1身份并替代旧尝试，旧partial输出完整保留为superseded_for_cpu_upgrade，不是失败也不是完成，不和新输出拼接。M1/A2/thinking与M3/A2/thinking原进程保留：保守重跑筛选使用max(请求完成比例,输出比例)<0.75*(1-1/短E2E倍率)，二者未通过，避免吃掉已有进度。其余26server及local4不重启。总有效60不变，M2仍取消。

替代manifest：server additions/cpu_native_76ad286/manifest.json；新case精确绑定76ad源码＋native二进制b52afe4fe0bae27f5eae38882a6204efaa14117ba7412e5b16673249f13018a9＋源码hash a16d31a88abdf98ad64cabcb1f98801c124ccf1de8b98fc1b187dc08a1ead725。旧manifest不改，additional_manifests新增22，excluded_case_ids排旧22，当前范围统计与页面只显示有效case。旧backup amendments/native_cpu_rollout_20260927T084943Z。

08:55UTC21native已运行，1个M3/A1/thinking因预留预算等待；无新case错误，已确认.so映射。控制器现20c2163fdd189b09bb366204684a81bcca5c4e63。已把之前人工执行的成熟内存计量自动化：server仅对age>=900s且progress<90s的worker按VmHWM×1.25/min1GiB更新占位，动态RSS检查保留。RAM192GiB/hostfree48GiB/disk20GiB不变；local原HBF8/4核/16GiB政策不变。M1/M3 20物理核心优先池保留。

EPYC7K62公开测试型号为48核96线程2.6GHz，用户所说52核需核实实例配额；新机不是本次软件优化前提，已有闲置可用于慢任务扩吞吐，不能承诺单项更快/当作必买。未连接新机。报告research/campaigns/hbf_p1_static_v1/diagnostics/cpu_optimization_v1/REPORT.md与D:/HBFidea/自动实验/M1-M3_CPU优化实现与验证.md。

50节最终状态更新09:05UTC：成熟内存自动计量已放行最后1项，现22native全部运行、server48/local4、8项M6等待、0正式完整完成/0错误；资源告警消除，预留187.54GiB、可用80.33GiB。最终45个本机唯一测试＋server8native测试、18核心对照＋6完整请求对照均通过。实现/验证/启用工作已完成，后续由程序继续。

## 51. 2026-09-27 现实CPU速度与HBFstudy对照；新候选未部署
用户强调QPS属于模拟世界，急需现实速度的大幅提高，允许优化代码/删除无用工作，并要求阅读其GitHub上的HBFsucks项目。已实际读取私有HBFstudy-reproduction、HBFstudy-research-archive及phase17 GDN/KDA backend。旧扩展已有Kimi Linear和typed state，但按component汇总cost；当前另有逐rank/层/缓存tile/传输波次的有限存储执行，所以不只是换模型。用户所说7–8小时尚未定位到同配置case，不作配对性能结论。HBFstudy原目录未修改。
本轮新增默认关闭TOKENSIM_CPU_SERVICE_PACKETS CPU候选：exact传输effect+资源行复用、可加统计延后汇总、支持miss的KV批处理、直接计算空闲primary单总线读写时序。14项测试通过；6对长上下文核心对照科学输出通过，CPU倍率仅1.07–1.27，不能宣称大幅提速，不因此再重启正式worker。新C二进制仅在本机开发树构建，未部署服务器。
另验证原TP2DP4分区的独立执行：M1/A2与M3/A3各12完整合成请求，4DP分区合并与原运行的请求时延、输出、rank内存计数一致。本机有后台负载的4进程实测墙钟分别1.794、1.238倍（含初始化）；不是全trace保证。DP执行当前仅诊断程序，正式manifest/队列/归并未接入。不能说已经给正式60提速，也不能说4DP必然4倍。
当前有效60、冻结worker、配置和队列均未改/未重启；不启动旧128/512或新GPU/QPS。用户可选问题待回复：先首组完整M1/M3对照，还是全部M1/M3总完工时间。未因问题停止现有任务。更大总CPU优化要把整段finite-memory状态转换编译成整数ID/紧凑数组执行计划，仍待实现，不能假装已交付。证据与下一步见manager/code/research/campaigns/hbf_p1_static_v1/diagnostics/bulk_cpu_v2/{REPORT.md,NEXT_FAST_EXECUTOR.md,direct_primary/paired_results.json,parallel_dp/results.json}。

## 52. 2026-09-28 细粒度必须保留；整段C++执行候选已完成本机验证，未部署
用户明确纠正：新模型需要这些细粒度访存，不能删掉重要细节。覆盖此前考虑粗系统替代后端的建议；当前只能做保持细节的宿主执行优化/等价并行，不缩trace、不改QPS、不删容量/LRU/脏写回/state/KV/专家/page/staging/link/timing。
已实现默认关闭TOKENSIM_COMPILED_WAVES：C++整段执行波次，首次使用原exact fabric求解，后续稀疏数值计划复用；共享的只读计划与各rank可变cache/fabric严格分离。KV读流和可加计数合批，时钟/方向即时更新、观察边界提交。14项compiled测试、14项旧packet回归、4项case绑定测试通过（有基础测试重叠，不相加当唯一数目）。
完整请求诊断发现并拒绝过候选bug：多个dirty KV victim被并发而非原顺序串行写回。已用serial_writebacks修复并加入专门测试，尚未部署的v2路径也修正；失败输出保留。
最终两对32完整官方traceB请求：M1A2 CPU202.379→131.763秒，wall251.521→159.593秒（墙钟1.576x）；M3A3 CPU59.174→49.294，wall75.514→67.965（墙钟1.111x）。整数账本及请求时序对照通过；M1仅累计service_busy_s存在最高4.26324e-11秒舍入差异，只有该观察量采用明确0.1ns绝对数值容差，其余沿用1e-9rel/1e-12abs，全部原始差异保存。不是全trace速度或真实硬件校准保证。
源码/证据manager/code/research/campaigns/hbf_p1_static_v1/diagnostics/compiled_waves_v3/REPORT.md、e2e/results_verified.json。新代码默认off，case必须绑定CPP源码/二进制hash；本轮没有改变任何正式worker/PID/队列，仅SSH读2case文件。服务器ABI/收益及重跑成本未测，因此未生成新manifest/approval或再次重跑正式60。所有诊断已结束；无后台GPT会话。更大提速继续保留细节推进缓存/状态执行器，不得恢复“删重要细节换速度”。

## 53. 2026-09-28 最新最终56项范围、双服务器自动推进与宿主侧瓶颈

用户最新直接指令将本轮正式范围改为M1/M3/M4/M5/M6/M7/M8×A1 SSD/A3 H3×thinking/traceA/traceB/coder=56；M2仅最后可选8项，A2/A4取消。优先级P0 M1/M3 > P1 M4 > P2 M5/M6 > P3 M7/M8 > P4 M2。B200原science config、prefix off、节点总4QPS、完整官方输入输出及scheduler/KV/memory/operator等科学参数不改；只有宿主加速允许改。TP2×DP4的四独立replica bundle已短样本核对科学一致、约2.5–2.7倍宿主墙钟；不得直接换DP8。P0目标代码eb6b2f09a6298a9c7b23da559249ca4c3da071b3，原native二进制哈希见用户本轮直接指令。已有正式worker不得重启、清空或跨版本拼接结果。

第二台服务器weipa@122.228.200.84:40906仅在/home/weipa/HBFidea下保存本任务代码、数据、队列、结果和诊断；52物理核心、两NUMA，正式上限48计算槽。原12个M1/M3非coder DP4正式bundle仍在跑，48槽原PID保持。M4 A1/A3各128完整长度官方请求smoke通过后，6个M4非coder正式项已排入同一队列；M5 A1/A3同类smoke通过后8个M5也已排入。M6 A1/A3smoke在备用CPU48/49运行，hbf-final56-admit-m6服务会在双postcheck通过后原子追加8项、只重启controller且验证保留全部科学worker PID。M7/M8原批准B200 A1/A3共16项已迁移并核对所有模型/架构/完整plan SHA；host-only wrapper提交afe109a79fe530d431456387c516a33f9d3883e7仅扩展静态P1模型允许名单，独立release运行。M7 A1/A3smoke在CPU50/51；hbf-final56-admit-m7m8会在M6放行后低优先级执行M8 A1/A3smoke，四组postcheck全通过才把16项追加到唯一正式队列。当前M6、M7/M8仍未正式放行，不得计作已完成。队列自动postcheck，manager后续对完整结果再独立复核。服务器明日上午11:00到期，不得保证56都在此之前完成。

第一台node04现有M1/M3四组coder DP4 bundle（每组4shards，CPU0–15）和M4 A1/A3 coder保留。M3/A3 coder曾因控制器状态误记失败，实查原结果仍有匹配活进程及四份持续增长shard；已按确切PID恢复running状态并启动hbf-dpbundle-coder-recovered自动后检，四组原进程未重启。旧A2/A4尝试是历史/暂停状态，不再用算力；不要把旧60或512队列当当前正式范围。

第二台服务器128完整官方M3/A1请求profile包含9231个dynamic-batch步、2622628次native wave执行、2580774次primary consume；细粒度有限访存占主要宿主时间，事件循环和JSON输出并非主瓶颈。GC关闭仅2.7%CPU收益；相邻阶段合并候选在M1A1/M1A3/M3A1/M3A3仅1.6/-1.0/4.0/7.9%CPU收益，已撤回源码、未部署。schedutil/turbo/NUMA先前实查正常；不为追求满载打断高进度case。完整诊断和队列证据在manager/code/research/campaigns/hbf_p1_static_v1/secondary_host/PERFORMANCE_FINDINGS.md、final56_followup、final56_m7m8_candidate；持续状态看STATE.md与两台各自queue_state.json/progress.json。当前私有Git分支research/hbf-micro-foundation已推送到791c9cd；科学worker仍使用其各自绑定的冻结commit，不随管理文档提交改变。

## 54. 2026-09-28晚：56项已配置、P0首批完成与资源调整

最新用户要求继续加快全部56，优先“几个小时内完成优先级最高的几项”。本轮不改变第53节的56格科学范围、A1/A3、B200、节点4QPS、prefix off、完整官方trace、细粒度KV/state/权重/HBF/SSD科学语义；不杀或重启高进度M1/M3正式case，不凭空把DP4改为DP8。第二服务器50个formal配置与node04六项合计56已齐备，但配置和入队绝不等于完成。M4/M5/M6及M7/M8各自A1/A3 128完整请求冒烟和自动postcheck通过；M6、M7/M8分别由独立服务在完全通过后自动追加并留下receipt，所有formal仍由第二服务器唯一dispatcher管理，未启用related-work机制。

截至本节记录，第二服务器M3 A1 thinking、M3 A3 thinking、M3 A1 traceA共3个完整正式结果既经队列postcheck，也经manager独立复核全请求/输入输出token、plan/config/原代码及native哈希、8rank、存储路径和窗口文件。证据在manager/code/research/campaigns/hbf_p1_static_v1/secondary_host/evidence/manager_p0_20260928T152850Z.json。其余P0中M3 A1 traceB约92%、M3 A3 traceA约90%、M3 A3 traceB约81%、M1 A1/A3 thinking约87/81%（上次详细快照）；coder四项在node04继续运行。完成时间只作按近期速率的估计，不能保证或将部分进度算完成。

第二服务器旧队列每个成熟worker至少预留12GiB，实测P0 thinking RSS约5.3–5.5GiB、M4早期1–2GiB，导致40/48槽时资源准入暂停而实际MemAvailable约103GiB。只改host-side reservation最低值为8GiB，并为后续重模型M6/M7/M8设32GiB专门底线；保留RAM预算160GiB、hostfree24GiB、磁盘20GiB、实时及历史峰值×1.25保护，原formal PID/代码/结果不动。四个M4/M5补位，总正式计算槽40→44，仍留物理核心。前80.7s和后104.6s九项P0输出速率中位比值1.012、个别起伏很大；没有系统拖慢证据，也不能据此宣称单项加速。不要为了显示CPU满载进一步压低保护。第一台node04仍有六个旧单进程M1/M3重复尝试在跑，明显落后于第二台DP4新尝试；当前未干涉它们。

详细现况优先读manager/code/research/campaigns/hbf_p1_static_v1/STATE.md；性能和版本证据看secondary_host/PERFORMANCE_FINDINGS.md与evidence/resource_ab。第二服务器预计2026-09-29北京11:00截止，必须在截止前优先保存已完成结果及必要证据，不得承诺全部56准时完成。后续对每个新完整结果做独立二次复核，旧A2/A4及M2不恢复。

## 55. 2026-09-29：M1/M3/M4全部完成、双地点归档、M5 DP2加速及新授权

用户最新仍以最终56项为正式科学范围，明确租用weipa继续跑直到实际关机（约北京时间23点，但本节仍可连接），实验室node04的大文件可放/mnt/n0n1/kyb；本机也可贡献4物理核。B200、A1/A3、四完整trace、节点4QPS、prefix-off、所有科学参数和细粒度存储语义不改；M2仅最后可选，A2/A4取消。不能把同一逻辑格在两个主机的部分进度拼接，正式结果必须独立完整。

M1、M3、M4各8项，共24/56已完整完成、归档并manager独立复核。完整结果根/home/kyb/HBFidea/session2/results/final56_archive_v1；其时点有25份逐文件SHA收据（24标准结果加1旧重复尝试），约12.15GB结果数据。实验室大盘镜像/mnt/n0n1/kyb/tokensimHBF_final56_20260929已对25份收据的12,147,776,481字节逐文件校验通过，Git完整bundle和两份native二进制也与本机哈希一致；远端原件不删。三路本机低优先级归档循环分别监看weipa、node04和本机M5结果，独立review循环核新完成结果，lab_sync循环每10分钟复制并核新收据。Windows易读索引D:\HBFidea\自动实验inal56\已完成实验清单.md及JSON，含已完成24项请求数、吞吐、TTFT/TPOT/E2E p50/p90与结果路径。不要把尚未归档或只有partial的任务算完成。

原本机M6 A3 thinking只有1.55%却占约21GiB，使23GiB WSL近耗尽。部分输出保留；本机旧hbf-local-hbf8队列添加缺失的.enable_local_compute条件并备份unit，局部重启Ubuntu WSL释放内存；远端实验未动。最新用户授权本机4核后，从独立冻结commit5acb5900816f76bffc699fa217dc06ebf285d0f9启动M5 A1/A3 thinking两项完整trace，DP2各占CPU0,2和4,6，当前正常推进、无需额外本机正式负载。M5 TP4×DP2是原有两独立DP replica的宿主并行，A1/A3各32条完整长度官方请求配对的request、8rank账本及全部窗口严格一致；墙钟分别1.604x、1.571x。只扩dp_bundle/run的模型几何允许名单，科学模型不变；代码已推到私有GitHub并保存完整bundle。另一组node04 M5 A1 traceA DP2/native尝试和M7/M8 A3 rank-process尝试是现有独立工作，不重复启动或热改。

weipa最后快照八M5与八M6均运行但尚未完整：M5约5–9%、M6约1–4%；没有断点续跑。租用机原任务继续运行至实际关机，已有结果和必要控制/进度快照已转本机/实验室盘。node04实测26物理核利用率平均约45.9%、SMT sibling约4.4%，rank-process任务分散占多物理核但有等待段；不能只因百分比低就开更多同芯SMT线程或擅改其他并行任务。M6是TP8DP1，不能按M5 DP2方法处理；其另有未冻结dirty native-fabric原型，未经本轮正式严格审查不得替换主实验。全部最新状态与下一步见manager/code/research/campaigns/hbf_p1_static_v1/STATE.md；大文件和归档收据不放Git。

## 56. 2026-09-29深夜：weipa实际已停、实验室盘归档、M5本机四核接力

用户最新要求weipa到23点前能跑就继续，允许本机4核和实验室node04加速M5/M6/M7/M8，明确/mnt/n0n1/kyb可存大文件。**实际复核覆盖历史百分比显示：weipa M5/M6的worker PID全部消失、progress/queue_state约4小时未更新，controller PID181602处于SIGSTOP；SSH可登录不等于实验仍在跑。** 另一同项目救援快照在node04 /home/kyb/HBFidea/weipa_shutdown_rescue_20260929保存了当时原代码、配置、partial输出，见Git research/experiments/backups/WEIPA_SHUTDOWN_RESCUE_20260929_SNAPSHOT2.json。M5/M6这些尝试无断点续跑能力；不要盲目唤醒controller或把partial当完成。租用机可随时到期，优先确保已完成数据安全。

M1/M3/M4各8项共24/56完整结果已独立复核。本机归档/home/kyb/HBFidea/session2/results/final56_archive_v1有25个逐文件SHA收据（另1个旧重复），实验室盘/mnt/n0n1/kyb/tokensimHBF_final56_20260929的25份结果12,147,776,481字节已逐文件复核、代码bundle与native哈希匹配。三类archive循环、本机独立review和lab_sync循环后台低优先级执行。可读对照索引D:\HBFidea\自动实验inal56\已完成实验清单.md/JSON，含24项的请求数、token、吞吐和TTFT/TPOT/E2E p50/p90；Git research/experiments是另一并发工作形成的正式56格科研索引，两者原始结果与规范不能混淆。

M5原配置TP4×DP2，两DP独立且common fabric的dp_synchronization=false。仅扩DP host执行允许名单的冻结代码5acb5900816f76bffc699fa217dc06ebf285d0f9已私有推送/保存bundle。A1/A3各32条完整长度官方请求严格配对，八rank内存/请求时延/全部窗口mismatch0；墙钟1.604/1.571倍。用户授权本机4核后，两项M5 A1/A3 thinking完整正式trace从本机独立release5ac启动，各DP2 bundle占CPU0,2或4,6，状态推进且本机内存有余量。A3之后traceA→traceB→coder已准备严格SHA配置和自动队列，只有前项完整成功才发下一项。node04另有M5 A1 traceA DP2/native队列及M7/M8 A3 rank-process正式尝试；不要重复这些代码/进程或绕开它们的科学核验。M6是TP8DP1，无法套M5 DP2；node04存在dirty native/rank-all研发候选但全trace吞吐尚未通过正式放行门槛。

node04两秒CPU采样物理核平均45.9%、SMT sibling4.4%，并非大量完全空置物理核心：M7/M8 rank子进程已分布到物理0-25，也存在等待/部分兄弟线程放置。不要因为监控总百分比低就直接开SMT线程或打断其他并行任务。当前最权威运营快照看manager/code/research/campaigns/hbf_p1_static_v1/STATE.md及Git research/experiments/STATUS_20260929.md；24项结果已经安全保存，余32项未完成，不得过度承诺。

## 57. 2026-09-30 当前运行实验的调度提速与完整数据保护
最新要求：加速所有当前运行实验，检查weipa是否关闭，完整保留细粒度访存/算子/KV/state/expert/链路与动态batch记录，不能只留E2E/TTFT汇总。
完整完成仍24/56（M1/M3/M4各8），7个不同逻辑case活跃；最新详细快照见manager/code/research/campaigns/hbf_p1_static_v1/STATE.md和secondary_host/OPERATIONS_20260930.md。
weipa最新SSH拒绝连接，按不可用处理；这不能单独证明物理关机。旧M5/M6worker已不存在，不能把陈旧progress当运行。完整历史/未完成尝试抢救快照保存在node04。M6及M7/M8 A1需要后续接续，不能宣称全56均在自动推进。
4个node04 M7/M8 A3的可逆120s亲和对照测到输出token速率比1.246/1.000/1.654/1.417。已启用仅主机调度的24物理核心共享池（CPU0–25排除M5专用22、25）；32rank进程验证生效。短窗口受阶段/进度量化影响，不是完整trace提速保证。科学worker/PID/输出、B200/QPS4/prefix-off/full-trace语义均未改；本机仍合计4核。
M5 A1 thinking由本机独占，服务器等待队列去掉重复thinking，仅接续traceB/coder；只重启等待控制器，正式父/子PID保持。
新M5 native/DP2及M78 rank-process结果入口已加入全文件归档/逐文件SHA/独立复核链。完整细粒度既有流与分片保留，不新增无界token×layer×page日志。精确运行代码（包括dirty patch、native库、data）已复制到/mnt/n0n1/kyb/tokensimHBF_final56_20260929/active_code_20260930并与源逐文件SHA一致；active_bindings_20260930另存20case和11引用profile。之前24正式结果及本机/数据盘镜像继续保留。
亲和程序及可关闭policy位于node04 /home/kyb/HBFidea/diagnostics，后台程序自动应用后续同版本M7/M8 A3任务，不需GPT频繁唤醒；停止控制进程/关闭policy时恢复仍存活且身份匹配的rank原亲和，不能停止整个实验进程组。详见STATE与绑定证据。

## 58. 2026-09-30 用户纠正：只提速现实代码执行
用户再次明确目标是程序现实运行速度，而非模拟世界GPU/模型速度。上一轮亲和改变本来也测主机每秒处理量，但今后必须明确报告host real wall秒数，不能用含糊tokens/s或simulated time当主机提速证据。
已实现主机端primary访存调用的引用/数组视图缓存：eb646924c27c541c8f788c2b5eadf22187d65ba4；旧计算/浮点累加顺序、现有effect LRU、实际LRU/容量/脏写回均保留。11测试通过。M8官方32完整请求现实耗时123.621→105.930s（14.31%减少）；四个32768上下文合成请求27.006→22.761s（15.72%减少）。每请求、全部细粒度窗口与八rank科学字段严格比较mismatch0。均是有限诊断，不代表整条trace或其它模型保证。
M7四请求未测得收益，未替换。M8等待中的A3 coder/traceB绑定新不可变release与精确commit/native/config approval；四个已跑M7/M8父/子进程未重启。等待控制器1583816、CPU亲和管理1583818，后者允许旧eB764和新eb646版本。新代码私有分支host/primary-refs-20260930；完整源码bundle/二进制/全部诊断流在本机session2/results/code_host_acceleration_20260930与实验室盘host_code_acceleration_20260930，未删既有细粒度数据。
其它CPU候选不足收益或有数值差异，均未放行，不能混为已部署。当前56并未全部完成/全部运行；科学范围、QPS4、full trace/output与B200不变。更详尽实测、候选失败和后续入口见最新STATE。

## 59. 2026-09-30下午：16项接续恢复、并发会话与唯一owner
最新任务仍是现实代码运行提速并完成最终56，保留所有细粒度数据/完整输入输出。完整完成24，实际正式运行10（node04八项+本机两项），另有M6 A1/A3两项128请求检查；其余22正式项已绑定owner与自动队列。新failover16为M6 A1/A3×四trace8项、M7/M8 A1×四trace8项。M8 A1检查128通过并manager复核，M7 A1 traceA/coder已开始；M6检查全通过后自动放行。
M6冻结native源26b7f9037e8ccebdf25b51a541be01f0a6b0d8cf，与此前43验证源码完全相同；M78A1从获验证救援源4ac原样冻结到424c8ff7d055fb7209631a9f17e6a1c4169b199f。16配置科学字段与原配置一致，仅迁移路径/host代码绑定。不启动旧A2/A4/M2/512范围。
另一个同项目会话Weipa Final Sync同时按用户授权扩到18附加slots并使用SMT30–47,49,50，还启动M5 H3 traceA；不能把逻辑线程叫新物理核，不能互相覆盖其资源设置或重复派发。当前dispatcher最后查1893476。全局owner去重：本机保留M5A3thinking；ONLY本机等待队列停用；服务器M5A3traceA当前计算不动，等待控制器1940266只接coder/traceB，不再重复thinking。M5A1thinking也由本机独占。
所有新结果已接全目录SHA归档/独立review/lab镜像（本机archiver36044），源码bundle/native/配置和队列在lab failover16_20260930及本机session2/results/failover16_code_20260930。检查不是正式完成；旧partial不能拼接。最新STATE、PROGRESS_20260930_AFTERNOON.md及Windows进度文档是接续入口。继续代码热点优化，不调模拟世界参数，也不保证几小时全56完成。

## 60. 2026-09-30图书馆：撤回本机四核，thinking移交服务器队列
用户因电脑噪音明确要求把本机几个实验移到服务器排队。此前本机4核贡献授权已被本条覆盖，未经再次明确授权不得恢复本机正式重计算或重型性能测试。
M5 A1/A3 thinking两个parent+四compute全部已停止并核实；先SIGSTOP降低噪音，后SIGINT使子进程flush并退出，原partial全部保留，另复制实验室盘partial_local_thinking_20260930。无checkpoint，服务器必须从完整trace开头重新跑，旧约17%不能拼接或冒充恢复。
两架构科学配置与服务器M5DP2/native版本除文件位置外一致，输入/计划SHA已核。A1等待controller2123635、A3等待controller2123639在各自当前traceA后优先thinking，再跑既有traceB/coder；服务器原计算PID129005/1894860均保留。M5两个thinking的唯一owner现为node04；本机followup已禁用，旧hbf-local-hbf8仍缺失启动条件。两个move/owner收据和STATE是权威纠正，不能恢复localowner。
不改变科学B200/QPS4/prefixoff/fullinputoutput/访存语义；保留全部细粒度文件，轻量归档可继续。服务器实验不依赖本机持续计算。

## 61. 2026-09-30用户要求24小时全部完成：实测不可承诺与六项启动修复
用户急用希望24h完成全56；不得为迎合期限偷偷缩短trace/输出、改QPS或删细粒度。约634现实秒测量，剩余32约8.40亿输出，24h需9726.5host output tokens/s，当前活跃合计436.3/s，约22.3倍差距；M8H3thinking单项需377.1/s，当前6.87/s，约55倍。仅是可行性窗口，不据此外推几百天完工日期，不承诺现有14–16%代码优化可达24h。
发现6M6在启动时0token失败：另一流程将frozen26b7f源推进到73a0def并有dirty开发，case绑定旧HEAD被保护正确拒绝。保持该开发树/现有两M6计算不动；新建tracked源码干净的m6_immutable_26b7f_20260930，恢复保存校验native，六失败原输出保留，新attempt -immutable-retry1绑定原validated26b7f和新manifest重新排队。等待dispatcher2162492，未杀旧计算、未绕过版本校验。六份规范化配置hash已核（排除自身hash字段），未跟踪fabric.so按精确SHA绑定；源码/native/配置/修复收据在lab及本机deadline24h_repair_20260930均校验保存。
优先需要数量级host算法/原生KV-LRU改进，开发必须在独立worktree，不能修改running的不可变release。本机图书馆禁重计算继续有效。最新STATE及deadline24h feasibility JSON为入口。

## 62. 2026-09-30最新48小时目标：继续主动提速，不能只等待
用户已将目标放宽到48小时，要求积极提高现实代码执行速度，不接受以目标困难为由停止工作。保持最终56/full trace/full output/science/fine memory细节；本机正式重计算授权仍撤回。保守目标2026-10-02 18:55北京时间。
本轮四个Python访存热点模块编译为保持Python对象数值语义的Cython版本，28物理测试通过；三组完整请求对照科学字段全部一致，官方traceA8耗时212.602→170.071s，thinking1完整1494输出349.111→281.578s。源码32891c3、独立冻结m8_cython_frozen_32891c3、source/native/compiled库精确绑定；TP8接口烟测完成且独立复核后才能放行未来M8H3。现有计算PID/输出均不动。
布局memo无收益、稀疏零计数更新仅3.6%微收益，均未进入正式，不能宣传成已部署。M6从验证过26b7f单独编译六模块，仍须测试和完整配对验证。另一会话M5已进入8205615冻结wave加速四条H3正式trace，新结果根m5_wave_formal_v1b/results及m5_wave820_parallel_v1/results已接入完整归档；旧M5等待队列暂停不能擅自恢复造成重复。最新STATE含全部执行入口和下一步。

## 63. 2026-10-01 最新最终64、32紧急与4项RAM后置
最新用户恢复M2的A1/A3四trace共8项，但放在当前剩余32项之后且允许48小时以后；最终64=已有56+M2八项。当前32 M5-M8仍是48小时硬目标，只优化现实host代码，保持full官方输入输出、QPS4、prefixoff、B200与全部细粒度访存。
M2并非仅权重变大：原批准hidden4096/60层/512专家top10/GDNvalueheads64/TP8DP1，M1为2048/40/256专家top8/value32/TP2DP4。代码66564c6复用通用详细HybridMoE路径，M2 SSD/H3 prefill/decode/state/KV/expert/capacity reference-native测试通过。八完整配置、两套8rank账本与自动后置队列deferred_m2_after_urgent32_v1已准备，不抢32算力；2026-10-02 18:55后且32完整结果独立复核/校验归档后，自动两128 smoke再最多4单线程worker。
实际RAM耗尽：可用0.7GiB、8GiBswap满，单M6 9–16GiB和TP8多份状态导致3GB/case估算不足。用户先同意暂停，随后明确同意结束4项保留全部输出并后置重跑。已结束M7 SSD traceA/coder（9.2%/6.4%）、M6 SSD coder/H3 thinking（各约0.7%）；原输出不删，before/after/final三阶段逐文件SHA保存在lab ram_recovery_20260930T172802Z。四新attempt -ram-retry1重新排队，绝不拼接partial。
RAM恢复约51GiB后其它案例增长，仍须48GiB hostfree、预算min192/MemTotal-48、新case32GiB预约，不能再盲目增加。仅控制器调整，其他高进度计算保留。
M8编译访存4模块28测试+三完整请求对照科学全一致，官方8请求现实212.6→170.1s、thinking1494输出349.1→281.6s。M6六模块50测试与A1/A3完整四请求均科学一致，实测1.136/1.092倍，尚不据此重启已有长case。
新增compactRPC052142b保留actor真实LRU和可选完整inspect，只消除统计时重复传送/重建全LRU，390完整输出与全部科学字段严格一致；10万缓存项这一统计环节0.3294→0.00749s、2.12MB→17.4KB。不能说整个case44倍；小case E2E尚未增益。未来M8H3 coder/traceB已绑定该冻结版；现有科学worker不换。
修复TP8汇总读取idle父进程而把几个诊断写0的旧bug，新4ef版读取实际child view，保留全部物理统计。源码/native/config/验证已双份校验保护并private Git分支推送，详见最新STATE；项目未全部完成，继续主动解决真实代码瓶颈。

## 64. 2026-10-01 RAM保护自动执行与统计副本压缩
RAM释放完成后，四个旧case全部parent/child进程已退出，final-after-exit文件再次SHA校验；四个全trace新attempt -ram-retry1已后置入队，不能算完成。新worker预约32GiB、hostfree48GiB、预算min(192GiB,MemTotal-48GiB)，未来M78需要80GiB可用RAM才能新发任务。当前其他高进度科学计算保留。
compactRPC052未来M8H3 coder/traceB正式模板已签发：不再为统计复制与重建全部LRU，真实actor状态保留，完整debug inspect仍可用；390完整输出的request/operator/memory-link/counter/dynamic-batch等全部字段无差异。10万缓存项统计传输环节约44倍（0.3294→0.00749s）且payload121倍缩小，不能称整个simulator44倍；小case E2E没有测得收益。所有细粒度原有结果流不删。
自动RAM安全程序ram_pressure_watchdog_20261001只在可用RAM<8GiB时暂停低优先M7/M8，不擅自结束其它生产任务，可用>=64GiB时逐项恢复；其状态文件报告暂停。自动派发仍遵守新的RAM门槛。源码/native/配置/测试已在lab和本机校验保护并private Git分支推送。最新64与M2后置要求见63及STATE，项目仍未完成，不停止实质host提速工作。


## 65. 2026-10-01 剩余24小时：排查实际卡住与修复调度
最新用户接受内存处理，要求排查运行实验是否卡住，现只剩24小时；紧急32的内部保守截止更新为2026-10-02 11:30北京时间。M2八项仍在32后、原批准18:55以后，不抢资源。全官方trace/input/output、QPS4、prefixoff、B200、GPU/缓存/LRU/访存时序与全部细粒度结果不得改。
实际14项在跑、18项等待/后置，已完成24项不变。CPU和进度短时采样显示14项均推进，没有观察到科学进程死锁。父进程等待子进程不等于卡住；M6 A1 traceA的父进程有shell队列父亲，不能因此漏统计。
内存再次11GiB时，发现M78子进程无界保留历史服务模板。用户明确另授权结束M7 H3 thinking(4085295整组10进程)，保留全部文件SHA备份并后置；已退出、11->31GiB，其第五新全trace attempt已排队。实际末进度约8.5%，提问中的7.7%为过早估计，以原progress为准。
host代码dfe54a2采用限额RAM+SQLite保存原始历史模板，保留旧has_local/RPC顺序/数值，不是新增模拟存储器或科研机制。20测试、M7四完整请求与M8两完整请求严格科学对照通过；4000模板99->3.5MiB仅是模板对象开销，不能称整个case内存比。未来M78H3五项绑定冻结版本，每rank64MiB/1024热模板、所有冷历史留lab磁盘，当前高进度科学worker不重启。
实际发现旧CPU亲和管理程序因结束case消失而崩溃，并恢复其他任务旧固定核心。已修生命周期、单例和退出竞态，现3614985；短窗口M7H3A现实6.2->25.7token/s，M8H3A36.4->56.5，thinking5.7->9.2，不能当完整trace固定倍数。程序3618177每180秒观察整组CPU/steps/output与进度时效，仅恢复死掉的host辅助程序，不自动重启/结束科学worker，不增加GPT会话或唤醒。
源码/native/配置/控制/完整验证已有lab+本机保护，feature私有Git已推送；最新STATE是权威入口。首要任务仍实际推进、真实失败修复与完整结果复核归档，不可宣布全部32/64完成或保证未经测量的24小时完成。


## 66. 2026-10-01 最新48小时要求与已执行M6升级
最新用户再次强调必须加速、不能以目标难度停工；紧急32仍按原48小时窗口至2026-10-02 18:55内部目标，不反复重置时钟，M2八项仍后置。科学参数与完整trace/output/细粒度结果不变，本机重计算仍撤销。
M6新代码2735d479已冻结，SSD8完整请求与H3四完整请求全部严格科学字段对照通过；H3旧样本333秒→134秒，但不是完整trace保证。优化包括原生传输缺失形式、已有原生缓存路径接到Engram直接读取、TP8 host并行、历史服务模板/已知key磁盘保存限额RAM、已验证primary refs复用。没有改模拟GPU结构和存储机制。
用户明确新授权结束五项约2.5–5%的M6旧任务并保留全部输出升级：1959481/1959482/2362369/2405848/2405850已退出，before/after全文件SHA备份m6_host2735_migration_20261001T064358Z；五新attempt与既有两RAM后置M6绑定2735。较高进度M5与M6 SSD traceA保持。新M6 SSD coder3868826与修复版本绑定后的M5 SSD coder3888535已真实正式运行。
发现M5三个待跑配置把fabric源hash误写为M6新版hash；其实际源码/二进制与此前已过gate的wave820一致。仅绑定更正、保留三个零进度失败、单独新attempt，未改科学内容。
剩余自动派发统一到failover16扩展队列，latest3894194；关闭重复/旧控制器，仅用户授权五科学任务结束，其他科学进度保留。P2 M5/M6先于P3 M7/M8，32GiB M6预约/hostfree48/RAM预算不盲目突破；实际PSS而非共享RSS重复计入。
M8批量rank通信6e922a4两完整traceB请求与1494输出thinking科学一致，小traceB约2.35倍、thinking仅约9%；只给后续M8 H3 coder/B，当前长任务未重启。M7同法反而慢，未启用。M6 4c96 static descriptor/GC freeze小样本科学通过但速度只约0.6%，尚未证明完整trace内存改善，不因小收益部署。所有源码/native/配置/gate/partial备份/控制/新的完整结果需保持双份保护与private Git，详见STATE。

## 67. 2026-10-01 剩余24小时：已验证的真实执行优化
用户最新剩余24小时纠正替代新48小时解释，紧急32仍M5–M8，内部保守截止10月2日16:10，M2八项仍后置，不重置时钟。完整科学语义与细粒度结果不削减。本轮真实发现完整coder约1500万个逻辑块对象与fork后GC扫描造成大规模COW。用精确逻辑计数/需要时展开旧对象、fork前GC freeze及静态描述一次传递，完整输入相同20步整组PSS20.05→7.33→5.79GiB；是早期内存测试，不是全case峰值或CPU倍数。物理块分配/缓存/LRU/脏写回/访存/科学字段不变，三物理不变量与完整请求流对照通过。M6新冻结20fc7e4，M5 SSD新冻结680fb52，详细绑定m6_compact_cases_v1/m5_ssd_compact_cases_v1。
M5 SSD TP4 host并行保持原TP4DP2，八完整请求全部科学字段一致，58.3→39.5秒约1.48倍；H3 TP并行反而慢，未部署。尚未启动的八项已升级；latest唯一dispatcher4117235，现有高进度全部保持。两项低进度SSD coder(M6 3868826/M5 3888535)结束保留输出改新版的具体许可问题尚未回答，不能擅自结束。
18:03实查24已完成，紧急32仍11运行/21排队，运行全部推进、无新增完整case，不能许诺样本倍数等同24小时全部完成。hostfree48/RAM预算/home20底线保留，完整输出源码结果双份保护/private Git。全部本轮478文件约65MB lab备份host_compact_tp_delivery_20261001，local转存/private push完成情况以STATE为准。

## 68. 2026-10-01 实际排错、两coder明确授权迁移与队列修复
用户重问授权后已明确“允许两项迁移，保留全部旧输出”。仅M6-SSD-coder3868826(6.843%)、M5-SSD-coder3888535(4.681%)结束；before_stop63文件、after_exit51文件全部SHA校验备份到coder_compact_migration_20261001T115430Z，WAL退出消失前的副本保留，不拼接partial。新正式完整版本M6 48116/20fc7e4、M5 60645/680fb52均已真实simulating。其他9高进度保持。
本轮11实跑全部推进、未见卡死/活跃异常/当前memory/IO pressure，配置、count边界、GCnot_modeled等通过；DP顶层未出现细粒度stream是各分片正在记录，24处两分片文件已确认，最终才合并，数据未丢失。
M7/M8四组完整请求对照与15不变量全通过，全部13待跑加入compact计数和fork前GC保护。冻结e485ef5/7fbfbc5/92c56c4，正式m78_compact_memory_cases_v1；连前8项共21项待跑全升级。只对M5H3thinking/M7H3traceA保留物理CPU池调整，短窗steps约35%增益不代表全case保证；其余有回退的恢复。最新affinity helper32822。
发现真实控制器bug：合并队列后一直保留启动24/32GiB预约、未按成熟实测释放，导致真实剩84GiB仍补位慢。已修复经验证版本完整输入载入、300秒且progress新鲜后按PSS历史峰值+50%动态预约；年轻/未知/旧progress保留初始，已验证M5/M6初始16GiB，其余初始不变；48GiB可用/RAM预算/home20底线不变。7情景验证通过，最新唯一dispatcher60643，所有科学进程保持。
完整新代码/native/四组gate/配置/control备份host_live_audit_memory_delivery_20261001(166文件约73MB)，两coder before/after约80MB均须local转存/private Git保护，完成状态以STATE为准。原截止不重置，M2后置，全部完整结果前不能宣布完成。

第68节归档校验补充：原始科研输出82文件已在lab和local逐文件SHA核验，未丢失。辅助host模板缓存归档曾按basename覆盖4目的路径；8个最终SQLite数据库从原进程目录完整补齐并核验，部分16旧WAL/shm临时字节快照退出后不能恢复，已明确记ARCHIVE_CORRECTION，不能声称114项均校验通过。归档脚本已改保留完整相对目录。20:25新M6-SSD-coder48116、M5-SSD-coder60645、M6-H3-coder65936均推进，加既有9项共12运行/20排队。新代码三branch及管理证据已private推送，全部科学数据与编译源码继续双份保护。

## 69. 2026-10-02 最新discovery与模型范围（替代旧优先级/A2/64矩阵）
M1/M3/M4修复与重跑由用户另派人负责，本会话不修改、不启动其重跑。当前主矩阵M1-M5加完整Kimi K3(新显示M6，内部M6_KIMI_K3)×A1/A3×四完整trace=48；A2取消；不得覆写老DeepSeek M6身份。旧M6/M7/M8慢项明确永久放弃，现仅保留仍在跑约48%的老DS A1traceA。旧M7/M8三项进程已不在，含约69%的M8高进度，原因未明，不能算完成/擅自重跑；33个partial文件已lab完整SHA保护。
优先短discovery，不笛卡尔积。M2/新M6只有A1+thinking，先极端轴32K/256K/1M@QPS4、1/4/16/64@256K，去重每model6点，共12；再每model smooth/bursty两点，共初始16。扩展轴/局部拐点只在测量有用后做。64真实连续请求同片段，实际源ordinal1886-1949，输出原样、到达原gap比例保留或明确smooth/burst变换、输入同比例缩放，新增padding标派生；当前context暂按输入+输出总上限、长度问题待答。M2官方262144，K3官方1048576，超原生标stress。
CPU最多23物理/46逻辑，预留20/23/24及46/49/50；已复核无越界。dispatcher276615、affinity122421、readonlyhealth122422；旧M2后48h gate已停，M5八项保持。新discovery隔离worktree manager/discovery/code、inputs+manifest campaign_v1，6测试通过，尚未有discovery结果：需要M2/K3正确A1模型/部署绑定，绝不拿原型和强制外存embedding制造bottleneck。状态/未完成与接续入口以最新STATE为准。
