# 对原 TokenSim 和 hbf 分支的纠误

- 对象：原 TokenSim `main`（`pku-lemonade/TokenSim` @ `a94554a`，2026-09-20）；`hbf` 分支（`0b8d751`，2026-09-01 快照，基于 main@`967692f`）。
- 修改位置：`HBFidea/tokensim-hbf`，本地分支 `hbf-generic`（不提交）。文中"原"指上面两个提交里的代码。
- 状态标记：**【已修正】** 默认行为已改；**【开关】** 加了选项，默认保持原行为；**【记录】** 只记录并给出规避方法。
- 每条都按：位置 → 问题 → 证据 → 影响 → 修改 → 如何验证。

---

## 一、hbf 分支

### H1 每 token KV 字节数算错（5/6 个论文模型）【已修正】

- **位置**：`TokenSim/config/cache_config.py:44-51`（hbf）：`head_dim = Dmodel / Nhead`；KV 头数由 TransformerRoofline 模型表的 `Grouped_Num` 推出；模型表本身在 `TransformerRoofline/hardware_models.json`（第 821–882 行等）。
- **问题**：TransformerRoofline 的模型表没有 `head_dim` 字段，也不认识 MLA，于是 head_dim 被当成 `hidden/heads`，MLA 模型被当成多头注意力（MHA）或 GQA。
- **证据**（与仓库自带的 HF config 对比，bf16）：

  | 模型 | hbf | HF config | 比值 |
  | --- | --- | --- | --- |
  | Qwen3-32B | 160 KiB | 256 KiB | 0.62 |
  | Qwen3-4B | 90 KiB | 144 KiB | 0.62 |
  | MiniMax-M2.7 | 124 KiB | 248 KiB | 0.50 |
  | GLM-5.2（MLA） | 384 KiB | 87.8 KiB | 4.38 |
  | DeepSeek-V3.2（MLA） | 1708 KiB | 68.6 KiB | 24.9 |
  | Llama-3.1-405B | 504 KiB | 504 KiB | 1.00 |

- **影响**：KV 字节数决定 GPU 能放多少块、卸载到 HBF/SSD 的读写字节数和传输时间，是 HBF 研究的核心量。
- **修改**：模型结构改由 `data/models/*.yaml`（从 HF config 转写）提供；`TokenSim/config/model_config.py` 新增 `head_dim` 与 MLA 字段（`kv_lora_rank`、`q_lora_rank`、`qk_rope_head_dim`、`qk_nope_head_dim`、`v_head_dim`），以及 `kv_cache_heads / kv_cache_head_dim / kv_cache_tensors / kv_cache_bytes_per_token()`；`TokenSim/config/cache_config.py` 按这些属性计算（MLA 每 token 每层存一个 `kv_lora_rank+qk_rope_head_dim` 的潜向量，TP 各 rank 各存一份完整副本）。
- **验证**：`tests/test_mla_models.py::test_kv_bytes_match_the_hugging_face_configs`（7 个模型与 HF 公式逐字节相等）、`test_latent_cache_is_replicated_across_tensor_parallel_ranks`；端到端对齐（`validation/hbf_alignment.py`）中 Qwen3-32B 的所有字节指标恰好 ×1.6000 = 256/160。

### H2 模型结构参数与自带 HF config 不一致，且 psla 会覆盖目录【已修正】

- **位置**：`TransformerRoofline/hardware_models.json`（GLM-5.2 第 846 行、Qwen3-32B 第 871 行、DeepSeek-V3.2 第 821 行、MiniMax-M2.7 第 882 行）；`data/psla/glm-5.2-753b.json:33-39`、`deepseek-v3.2-685b.json`、`minimax-m2.7-229b.json` 中的结构字段。
- **问题 / 证据**：
  - GLM-5.2：表里 72 头、hidden 9216、96 层；psla 里 hidden 9216、`moe_intermediate_size` 1632、`num_moe_layers` 93。自带 HF config 是 64 头、hidden 6144、78 层、`moe_intermediate_size` 2048、75 个 MoE 层。
  - Qwen3-32B：FFN 写 27648，HF 为 25600（27648 是 Qwen2.5-32B 的值）。
  - DeepSeek-V3.2：FFN_Hidden / `moe_intermediate_size` 写 3136，HF 为 2048。
  - MiniMax-M2.7：`Nhead` 48、`Dmodel` 3072，隐含 head_dim 64，HF 为 128。
- **影响**：参数量、计算量、KV 字节数全部偏离；psla 通过 `with_moe_override` 会覆盖模型目录，所以修正目录也不够。
- **修改**：模型 YAML 由 `scripts/hf_config_to_model_yaml.py` 从 HF config 生成（原 JSON 移到 `data/models/hf_configs/` 作出处）；论文模型的 psla 只保留负载与 SLO，架构以模型 YAML 为唯一来源。
- **验证**：`tests/test_mla_models.py::test_parameter_counts_match_published_sizes`：Qwen3-4B 4.0B、Qwen3-32B 32.8B、Llama-3.1-405B 405.8B、DeepSeek-V3.2 671.0B、Kimi-K2.7 1026B、MiniMax-M2.7 228.7B，均在公布值 3% 以内。

### H3 权重大小估算公式错误【已修正】

- **位置**：`TokenSim/config/cache_config.py:76-110`（hbf；来自 main 旧版，main 新版已替换）。
- **问题**：稠密模型按 `(12·L·D² + 50000·D)·2` 字节估算，默认 MHA 且 FFN = 4D；MoE 路径中专家只算 2 个矩阵（SwiGLU 实际是 3 个），而且权重一律按 bf16（2 字节）计。
- **证据**：

  | 模型 | hbf 估算 | 实际 | 比值 |
  | --- | --- | --- | --- |
  | Qwen3-4B | 3.0B | 4.0B | 0.74 |
  | Qwen3-32B | 20.4B | 32.8B | 0.62 |
  | MiniMax-M2.7 | 152.3B | 228.7B | 0.67 |
  | DeepSeek-V3.2 权重字节 | 1367.7 GB | 671.0 GB（fp8） | 2.04 |

- **影响**：GPU 上可用的 KV 块数、"模型放不放得下"的判断都错了，进而影响抢占、卸载频率。
- **修改**：采用 main 的 `ModelSpec.total_params()` / `attention_params_per_layer()`（按 q/k/v/o、SwiGLU 三矩阵、专家、路由、词表计算），补上 MLA 投影参数（q_a / q_b、kv_a、kv_b、o_proj）；按模型 `dtype` 计字节（fp8_block、int4_wo 等）。
- **验证**：同 H2 的参数量测试；`test_attention_parameters_follow_the_mla_projections`。

### H4 硬件表算力口径混用、容量写错【已修正】

- **位置**：`TransformerRoofline/hardware_models.json` 第 359（H100）、372（H200）、385（B200）行。
- **问题 / 证据**：只有一个 `TFLOPS` 数。H100 = 1000（≈BF16 稠密 989），H200 = 1979、B200 = 4500 是 **FP8** 稠密值；H100 `Capacity` 写成 96（SXM 为 80 GB）。
- **影响**：H100 与 H200/B200 之间的算力对比被放大约 2 倍，跨代比较失真。
- **修改**：改用 main 的设备目录 `data/devices/*.yaml`：按 dtype 分别给出峰值，每个数带 `source_id` 和证据等级（A/B/C/D）。
- **验证**：`tests/test_hardware_catalog.py`（main 原有）。

### H5 HBF 显存方案写死在代码里【已修正】

- **位置**：`TokenSim/config/accelerator_memory.py:39-48`（hbf），`_PRESETS` 只支持 (H100/H200/B200) × (HBF1/HBF1-48GiB/HBF2) 共 8 组；`TokenSim/mooncake/config.py` 的 `accelerator_memory_preset / hbf_preset / target_hardware`。
- **问题**：加速器显存是由连接器配置里的预设名"反向改写"硬件表实现的；任何新的显存点、新卡都要改代码；显存属性挂在 KV 连接器上，语义错位。
- **修改**：删除 `accelerator_memory.py` 和上述字段（旧配置会报 `ConfigurationError` 并指向新写法）；新增**派生设备**：设备 YAML 写 `base_device`，或在集群 worker group 写 `hardware_overrides`（`TokenSim/hardware/device/derive.py`、`catalog.py`、`context.py`）。派生设备借用基准设备的实测算子表，并乘以 `分析式(派生)/分析式(基准)`（`TokenSim/latency/operator_table.py::_for_device`）。论文的 6 组方案改为 `scripts/hbf/make_configs.py` 中的预设数据。
- **验证**：`tests/test_derived_devices.py`（继承、内联覆盖、只改容量时与基准逐位相同、带宽减半时小批解码慢 1.6–2×、长 prefill 慢不到 15%、生成脚本输出）。

### H6 HBF 层"整个 prompt 命中不重算最后一块"，与 SSD 不对称【已修正】

- **位置**：`TokenSim/kv_transfer/connectors/mooncake_store.py:70-78`（hbf），条件里加了 `offload_tier != "hbf"`。
- **问题**：vLLM `MooncakeStoreConnector` 的参考行为是：整个 prompt 命中时，最后一个块仍要计算（需要算出 logits）。hbf 分支只对 HBF 层跳过这一步，于是 HBF 命中可以让 prefill 计算量为 0，SSD 却不能。
- **证据**：原测试 `tests/test_mooncake_simulator.py:659` 名为 `test_store_connector_hbf_hits_use_same_schedule`，却在第 683 行断言 HBF 命中 32 token，而同样场景下 SSD 为 16 token。
- **影响**：HBF 与 SSD 的对比偏向 HBF。
- **修改**：去掉 tier 条件，所有卸载层统一按参考行为处理。测试改为断言 HBF 命中 16 token、1 个块。
- **验证**：`test_store_connector_hbf_hits_use_same_schedule`（已改）。

### H7 HBF 命中的 token 被记成 DRAM 命中【已修正】

- **位置**：`mooncake_store.py:83-86`（hbf）：`if hit.tier == "ssd": disk_hit_tokens += … else: memory_hit_tokens += …`。
- **影响**：结果里 `mooncake_memory_hit_tokens` 包含 HBF 命中，`mooncake_disk_hit_tokens` 漏掉 HBF 命中；而同一文件里的 `disk_tier_hit_count` 又把 HBF 计入了卸载层，两个统计自相矛盾。
- **修改**：按 `MooncakeStore.is_offload_tier()`（ssd 与 hbf）统计。
- **验证**：同 H6 的测试中断言 `mooncake_disk_hit_tokens == 16`、`mooncake_memory_hit_tokens == 0`。

### H8 HBF 层悄悄忽略 `load_async / transfer_overlap`【已修正】

- **位置**：`mooncake_store.py:215-228`（hbf），保存路径里 `offload_tier != "hbf"` 使 HBF 的异步与重叠设置无效。
- **影响**：配置写了异步，结果却按阻塞计算，而且没有任何提示。仓库自带的 HBF 配置两项都是 `false`，所以不影响已有数值。
- **修改**：删除 tier 条件，是否异步只由配置决定。
- **验证**：全部 Mooncake 测试（30 个）通过；V3 对齐中调度指标与 hbf 原版完全一致。

### H9 HBF 读取被传输引擎的网络带宽封顶（建模选择）【开关】

- **位置**：`mooncake_store.py::_build_load_plan`（hbf 第 299–315 行附近）：从卸载层读回时，SSD 走 `nvmeof`，其它层（含 HBF）走存储 `protocol`（示例配置为 `rdma`，默认 50 GB/s），再串行叠加介质时间。
- **影响**：1200 GB/s 的 HBF 实际上被 50 GB/s 的网卡带宽封顶。论文的结论依赖这一假设，但配置里看不出来。
- **修改**：新增 `offload_protocol`（默认 `None` 即原行为），可设为 `nvlink` 等，并配合 `protocol_bandwidth_gbps` 使用；在 `docs/hbf.md` 里写明。
- **验证**：`test_offload_protocol_selects_load_path`。

### H10 A100 上标定的全局系数被用于所有硬件【已修正（随 main 替换）】

- **位置**：`TokenSim/latency/base.py:10-12`（hbf）：`PREFILL_SCALE = 1.41`、`PREFILL_OFFSET_SECONDS = 0.009`、`DECODE_SCALE = 1/0.55`，对 H100、B200 和所有 HBF 变体一视同仁。
- **影响**：换卡、换显存方案时，延迟里始终带着同一组与硬件无关的修正系数。
- **修改**：延迟模型换成 main 的算子表后端（实测表 + 分析式回退，出处可追溯）。
- **验证**：V2（与 main 逐字段一致）。

### H11 main 的示例集群被改成虚构硬件【已修正】

- **位置**：`data/clusters/8_a100/moe_tp2_dp4.json:19,25`（hbf）：`"hardware": "A100-40G-DIY-7"`（roofline 表里一台 1024 GB 容量的实验用 A100）。
- **影响**：按 main 文档运行 MoE 示例时，实际跑在 1 TB 显存的虚构卡上，而且没有任何提示。
- **修改**：恢复 main 的 `A100-40G`；删除 `h8_diy7.json` 等 DIY 集群。
- **验证**：V2 用例 `moe_toy_tp2_dp4` 与 main 逐字段一致。

### H12 文档与示例数据被 .gitignore 排除【已修正】

- **位置**：`.gitignore:15-16`（hbf）：`/dataset/`、`/docs/`。
- **影响**：main 的 `docs/*.md` 与 `dataset/` 示例（`scripts/use_dataset.sh`、多处测试依赖）在 hbf 分支里缺失。
- **修改**：`.gitignore` 以 main 的为准，恢复 `docs/`、`dataset/`。

### H13 实验专用内容混在模拟器里【已删除】

不算"错误"，但它们把通用模拟器绑在一篇论文上：`scripts/hpc/`（MiniMax 的 Slurm 扫描）、`scripts/run_qwen_traceA_models.sh`、`scripts/generate_qwen_block_variants.py` 及其测试（用"前 75% 子块"启发式把 16 token 块的哈希粗化成大块，不是精确的前缀语义）、`paper-finding` / `paper-solution`（指向私有仓库的 gitlink）、`tasks.md`、12 个 `mooncake_store_{h100,b200}_…` 预设、TransformerRoofline 的 notebook 和成本/PIM 搜索脚本。

---

## 二、原 TokenSim main（hbf 合并后继承）

### M1 解码注意力按上下文分桶逐桶求和，异构批次被高估 5–11 倍【开关】

- **位置**：`TokenSim/latency/operator_table.py:234, 246`（main）：解码请求按 128 token 上下文分桶，每桶查一次 `generation_attention` 表，再求和。
- **问题**：实测表里每次查询都包含一个 kernel 的固定开销（H100 上约 13 µs）；真实 vLLM 对整个 ragged batch 只发一个 kernel。上下文长短不一时桶数多，固定开销被重复计入。
- **证据**（Qwen3-32B、TP8、H100、traceA 前 300 个请求中抽样的上下文，每层）：

  | 批大小 | 桶数 | 逐桶求和 | 单 kernel（按平均上下文） | 比值 |
  | --- | --- | --- | --- | --- |
  | 8 | 6 | 79.8 µs | 14.9 µs | 5.35 |
  | 20 | 14 | 192.6 µs | 16.9 µs | 11.38 |
  | 64 | 28 | 400.0 µs | 37.8 µs | 10.59 |

  端到端（HBF 场景）：TPOT p50 在逐桶模式下为 32.4 ms，单 kernel 模式下为 11.96 ms（hbf 原版为 9.06 ms）。
- **影响**：高估的正好是 HBF 研究最关心的、对 KV 带宽敏感的解码注意力。
- **修改**：新增 `--decode_attention_grouping {bucketed,ragged}`，`ragged` 按整批一次查表、上下文取平均（总 KV 流量不变，固定开销只付一次）；默认 `bucketed`，保持与 main 一致。
- **验证**：`tests/test_decode_attention_grouping.py`；是否改默认，由真机校准（V5）决定。

### M2 vLLM 的 `fp8_block` GEMM 实测表异常【记录】

- **位置**：`data/operator_data/b200_sxm/vllm/gemm_perf.parquet`、`data/operator_data/h100_sxm/vllm/gemm_perf.parquet` 中 `dtype = fp8_block` 的行。
- **证据**（同一形状、同一设备，不同后端的查表值）：

  | 设备 / 后端 | 16×1536×7168 | 16×3072×1536 | 256×1536×7168 | 4096×1536×7168 |
  | --- | --- | --- | --- | --- |
  | B200 vllm | 180.0 µs | 176.8 µs | 189.1 µs | 176.0 µs |
  | B200 trtllm | 11.0 | 7.1 | 12.9 | 50.0 |
  | B200 sglang | 11.1 | 14.1 | 14.1 | 49.1 |
  | H100 vllm | 60.2 | 58.1 | 93.6 | 140.3 |
  | H100 trtllm | 13.3 | 6.6 | 18.3 | 124.2 |

  B200 的vLLM值存在明显计时地板。后续读到采集器对fp8_block关闭CUDA graph，说明计时路径差异是候选原因；单凭跨框架差异不能断定数据错误或造假。
- **影响**：main 在 2026-09-18 起把 vLLM 设为默认后端，所以 fp8-block 模型默认会慢好几倍。MiniMax-M2.7 的 TPOT：vllm 表下 32.0 ms（H100）、49.6 ms（B200，反而比 H100 慢）；trtllm 表下 7.8 / 5.7 ms。DeepSeek-V3.2 在 8×B200 上：vllm 表 101 ms，trtllm 表 31 ms。
- **处理边界**：选择与目标框架一致的算子包，记录计时路径差异。trtllm/sglang只能作为不同运行栈的对照，不能因更快就代替vLLM真值；本次不擅自上报或改写这些上游数据。

### M3 缺少 MLA、缺少"改一台已有设备"的机制【已补齐】

- 原 `ModelSpec` 只有 GQA / MHA，DeepSeek / Kimi / GLM 类模型无法正确表达；设备只能整份新写 YAML，做显存方案扫描不方便，也没有复用实测表的办法。
- 补齐方式见 H1（MLA）与 H5（派生设备）。另新增 `scripts/hf_config_to_model_yaml.py`，任意 HF 模型一条命令入库。

### M4 Mooncake 配置里的未知键报原始 `TypeError`【已修正】

- **位置**：`TokenSim/mooncake/config.py::parse_mooncake_config`（main）直接 `MooncakeConfig(**raw)`。
- **修改**：未知键报 `ConfigurationError` 并列出键名；已移除的预设键给出迁移提示。
- **验证**：`test_removed_accelerator_preset_keys_are_rejected`。

### M5 初始逐元素表缺失，后续已补充一组设备【部分修复】

初始main没有逐元素实测表。之后A6000已补采84行CUDA graph逐元素数据；其他缺表设备仍明确走分析式。不能再写“所有设备都缺失”，也不能把一台卡的补采推广到所有GPU。

---

## 三、对齐性证明（修改没有引入新偏差）

| 检查 | 结果 |
| --- | --- |
| 单元测试 | 2026-09-24修复后：271项全量测试、另2项导入专项通过；13项验证工具测试通过 |
| 与 main 对齐：8 个固定种子用例 | 已有字段逐字段相同（只多出新字段） |
| 与 hbf 原版对齐：HBF / SSD 各一个 traceA 300 请求场景 | 卸载调度完全一致（命中 284、put 294、写块 44205、前缀命中率 0.2881）；字节指标恰好 ×1.6000（= H1 的 KV 修正） |

脚本：`validation/run_cases.py`、`compare.py --ignore-added`、`hbf_alignment.py`。


## 四、接续实现与验证纠正（2026-09-24）

- **融合算子重复计价与缺项**：残差加对应fused_add_rms_norm时按add_rmsnorm计价；增加q/k norm；graph模式计时与单次launch计时分开保留。
- **混合批次路径**：FA2的混合prefill/decode与纯decode路径不同，允许具名数据包包含mixed_decode_attention表；没有该表的设备保留可追溯回退。
- **上下文分布**：ragged均值法修复重复kernel固定开销，但不保证捕捉长尾分布代价。新增step导出的均值/CV/最大值/各请求长度；A6000专用拟合没有升为通用核心。
- **按步KV分配**：新增可选scheduled模式，完整输入准入检查、本步分配、增量前缀提交、抢占步不重新准入、保持运行队列准入顺序；eager保留原行为。当前scheduled只支持本地KV，未宣称改善所有压力场景。
- **实验失败被掩盖**：旧evaluate.py即使子模拟全部失败仍返回0。已修为执行失败返回1，准确性要求未过返回2（--require-pass）；空匹配/重复ID/不同长度/失败样本不再静默通过。
- **吞吐口径**：有send_offset时按实际发送时间而非计划时间计算；输出数量使用实际completion_tokens，范围注明为成功匹配请求。
- **来源记录**：新run_manifest保存命令、计划身份、模型/集群快照；结果simulation_config保存调度与服务参数。完整数值见 `validation/realhw/VALIDATION_REPORT.md`。
- **论文误读纠正**：原TokenSim论文III.C的低于1%结果也含请求延迟P50/P99/max，Claude此前“可能只是吞吐”的推测不成立；其验证范围是A100/LLaMA2-7B/vLLM0.6.2/ShareGPT多QPS。跨架构不能直接继承该精度结论。
- **验收边界**：8项main已有字段仍完全一致。HBF历史对照的读取字节为0，不能用来证明HBF读路径准确。当前真机10组不是全部5%达标，残余项如实保留。


## 五、逐项误差修复（2026-09-24本轮；不覆盖历史证据）

- **错误资源对齐**：真机全部旧日志KV池12086块，旧验证cluster却是11846块。具名cluster reserve已修正；`validation/realhw/runtime_evidence.py`与evaluate增加实际容量门禁。仅改容量使thinking平均TTFT误差88.4%→59.8%，是明确的部分因果证据。
- **回放前处理进入计时**：`replay_vllm.py`原计时后生成输入，coder首send晚1.184秒。改为先生成payload；`replay_alignment.py/run_sim.py`按逐请求实际send_offset重放且保持ID/失败负载。
- **测量协议混用**：`collect_mixed_attention.py`支持真实capture最大长度/空行padding，显式capture失败不静默换launch计时。`collect_serving_attention.py`与importer提供280 uniform/624 ragged测量、内核区间和几何验证，并清除新覆盖区内旧协议夹杂点。`LookupPolicy`轴配置按表生效，未给GEMM误套linear轴。
- **in-engine GEMM差异**：`import_profiled_gemm.py`检查ModelSpec几何和GPU调用序，合并split-K，192个step导入131点；原默认包保留，当前具名包vllm_runtime_v3。
- **抢占恢复/块回收错误**：`kv_cache_manager.py`、`block_manager.py`、`free_queue.py`、`llm_scheduler.py`在scheduled下保留计算context、请求私有生成key、tail-first释放、unhashed队首、重复物理副本和null块。真实调度trace的抢占恢复有384 token命中，旧实现遗漏。测试 `test_preemption_cache` 覆盖恢复与不误共享。
- **单query逻辑phase误判**：`operator_table.py::_attention_core`按数据包声明将q1 context合并到single-query内核路径；MLA不继承。曾把q1/KV3910虚增为2.9秒attention。`test_attention_dispatch`覆盖。
- **矩形attention放大固定开销**：`_attention_prefill`原按FLOPs比例放大整个square表延迟；q10/KV2458等会误计约0.2秒。新增可选prefix_attention表、108个独立实测点与真实矩形工作量。`test_prefix_attention`覆盖读写/窗口/固定成本；没有测量表的旧模式仍是近似，不冒称已全部实测。
- **逐项解释而非只报均值**：新增 `validation/realhw/ERROR_ANALYSIS.md`，列出原来每一项失败的旧/新值、当前新增失败，以及原因的证实程度。当前整体仍未过5%，特别是thinking TTFT P90仍+20.7%；不以TPOT/E2E均值全部小于5%代替完整验收。
- **未推给真机噪声**：thinking完整真机复测150成功，TTFT均值仅变化0.349%；未修改系统驱动/安装的vLLM，诊断hook仅进程级启用。271项全量+2专项+13工具测试通过；8项main既有字段一致；源码不提交、不推送。


## 六、残余误差再归因与校准纠正（2026-09-24）

- 新要求允许保留特异性小偏差；不再以全部16指标低于5%作为无条件停机门槛，仍保留原始failed_checks。
- thinking真机P90复测仅+0.723%，不能解释模拟+20.66%。±1%统一步时诊断使该P90误差分别+6.24%/+30.25%，说明内存压力队列可放大微小成本残差；没有把0.99写入正式预测。
- `calibrate.py`此前默认把整机TPOT残差拟合成固定step overhead=187.5us，受控23个decode形状真实−模拟中位数却为-162.99us。改为默认保留配置，独立模式用受控step报告和模型/后端来源；legacy端到端拟合需显式选择。附加开销按非负约束取0，输出延迟仍只用ShareGPT校准。
- 修复后的统一10组：thinking平均TTFT+5.85%、P90+15.88%，coder平均+3.50%。近阈值的个别组退化也记录，没有按通过率择优。工具16项测试通过，本轮未改运行时核心。
- 不能把所有剩余尾部都称为随机噪声，也不能把尚未验证的异步管线近似称为已证实主因；逐项分类/绝对差/证据在 `validation/realhw/RESIDUAL_CAUSES.md`。
- HBF v4论文§4.1仅将真机验证归于原TokenSim，HBF扩展公开的是守恒、顺序、确定性和计数器回归；未找到扩展后的逐请求真机误差矩阵。另一个远端分支为agentx-support，属于闭环AgentX实验扩展，作者研究计划仍记录显著差距，未整支合并。


## 七、真机参考的可信度边界（2026-09-24）

旧日志中原10组的9个结束快照均86–87°C（traceB缺收尾）；6组有连续频率/功率，4组只有快照，但均缺连续限频原因和功率上限。之前由两次thinking回放接近直接排除测量系统偏差，说得过强：两次可以同时处在类似功率/散热条件下。高温/变频不能单独证明确切热限频，也不能给15.88%残差扣除一个臆测的硬件份额。

已增加只读measurement_health采集/解释，保留unknown和失败，不把空闲低频判成热限制，结果单列环境资格；run_real监控清理覆盖本次启动的进程。22项工具测试、替代CLI成功/失败路径、shell语法检查通过；新路径尚未真机运行（SSH两次拒绝握手）。本轮未修改运行时核心或设备驱动/频率/功率。

用户最新接受剩余约15%的P90作为已知限制；按该范围完成本轮精度收尾，不继续无依据特化，不把严格未过5%写成通过。完整证据见validation/realhw/MEASUREMENT_REVIEW.md。


## 八、P90进一步归因与通用profile修复（2026-09-24）

真实batch和导出的scheduled_requests对齐后，请求82在旧模拟晚结束约3.29秒，阻塞后续KV准入。旧ragged修正跨FA2 active-grid波次混合比例，加上lognormal采样对长短混合覆盖不足，是已证实的成本模型偏差。B22独立短测中旧attention高估13.35%，最终v6约+0.07%。

新增refined_batch_regimes分层细域：在覆盖内隔离不连续边界，细域缺测时回原粗测量并显式统计，不能丢失整个ragged代价。首个v4细域方案造成traceA×4退化到-14%，已拒绝保留为实验；最终v6通过全10组统一评估，没有挑各组最佳参数。

独立双峰测量648点补充原624点，原真实case仅验证不训练；留出另一种排列324点的比例MAPE5.50%→1.03%。最终thinking TTFT P90+15.88%→+0.28%，对另一轮真机-0.43%；均值-1.72%、P99+0.75%。服务常数保持原独立校准，未按真实P90反向调系数。277测试通过，8/8 main已有字段一致。

新监控已上机：短case温度最高53°C、未见热限制；合成采样最高85°C、观测到热/功率限制。该设备实际运行状态是测量范围的一部分，不能宣称无环境误差，也不能把修复前15%全归于硬件。详见validation/SIMULATOR_REVIEW.md。


## 九、HBF架构研究分支的新路径纠误（2026-09-25）

- **问题与原位置**：新增 `TokenSim/hardware/hybrid_moe_memory.py::process_step` 曾先加载整层固定权重与全部活跃专家，再访问GDN状态/KV，最后按层数均摊单步计算时间。该顺序把尚未执行的专家权重置于有限近端缓存淘汰风险下，也把GDN、full-attention和MoE的不同算子预算抹平；这是研究分支新路径的问题，不归咎于原TokenSim。
- **证据与影响**：M1/A2/TP2的32-token输入在一层路由出168个专家时，首次访问GDN状态前只剩104个专家对象驻留；其余64个已被后续加载淘汰，尽管模型尚未计入对应专家计算。这会错误放大或改变HBF读量、缓存重用和关键路径延迟。
- **修复**：权重组件显式标注 `access_stage`，拆开attention/GDN输入和输出投影、router、shared FFN与final norm；后端输出逐层mixer前/core/后、FFN及TP通信预算，并检查预算总和守恒。有限缓存路径按mixer→router→逐批专家执行→shared FFN→head顺序运行，每批权重在下一批加载前计入计算和近端读取。M1/M2全局loaded-text字节保持35,712,078,336/398,629,212,672不变，四份逐rank驻留台账同步重生成。
- **验证和边界**：针对性测试覆盖预算守恒、A2专家批次消费前仍驻留、2049-token输入分片后decode、M1/M2的TP执行；M4原路径回归通过。阶段内算子和专家波次成本仍是分析式预算的确定性分摊，不等于B200/HBF真机实测校准。
- **同源遗漏：FULL-KV历史读取**：第一轮修复后，`hybrid_moe_memory.py::_touch_attention_kv`仍先读取整层旧KV，再由外层统一计入attention core和近端读取。M1/A2单请求一层32768个历史token需32 MiB KV，超过单stack可用20 MiB；原路径读完32个1 MiB块后只剩19块驻留，13块尚未消费就被逐出。现改为每块读取后立即计入该块的近端访问和分摊core预算，再取下一块；新KV写入按有效token字节计，外层不重复收费，并检查连续因果边界。独立大KV用例验证32块消费时均驻留、33,554,432 B读/1,024 B写和core预算守恒；分片prefill→decode用例核对每步近端KV字节。保留在线attention累积工作区假设，不声称逐CUDA-kernel执行模拟。

## 十、Kimi Linear研究配置纠正（2026-09-25）

- **问题与原位置**：旧通用目录 `data/models/kimi-linear-48b-a3b.yaml` 按转换脚本默认值把最大上下文写为4096，未使用官方 `model_max_length=1048576`；没有逐张量BF16/FP32驻留账本。新HBF混合路径最初假定所有层均为MoE、只有GDN线性层，且按GQA公式分片全文KV，因此不能直接承接Kimi的首层Dense FFN、20层KDA与7层MLA。
- **证据与影响**：官方固定revision `e1df551a447157d4658b573f9a695d57658590e9` 的config与20个Safetensors文件头给出20493个张量、98,245,528,576 B：BF16为98,245,198,336 B，KDA `A_log/dt_bias` FP32为330,240 B。模型实际26层MoE、1层Dense FFN。压缩MLA潜状态每token每层576个BF16值，TP2各rank完整复制；若按普通32头KV或再除TP，容量和流量都会错。
- **修复**：独立的 `kimi-linear-48b-a3b-bf16` 研究profile从固定配置与形状元数据生成21组模块权重，区分TP分片/复制与层内访问阶段；混合HBF路径仅为实际MoE层生成专家对象，执行首层Dense FFN权重，并允许KDA固定FP32矩阵态与独立卷积态、复制的MLA潜KV。MLA持久缓存采用vLLM式压缩路径；官方Transformers参考实现会展开K/V，未与本路径混用。
- **验证与界限**：M3 TP2每rank模型权重49,159,325,440 B；每请求KDA矩阵态20 MiB、卷积态737,280 B；MLA历史KV 8,064 B/token/rank。A2/A3小型端到端与超单片工作区prefill测试通过。KDA/MLA执行时间和路由仍是标源的分析预测及固定seed合成路由，没有B200/HBF真机误差保证；prefix-on需后续状态快照。
- **共享专家附加门控的跨模型误计**：`operator_table.py` 原共享专家成本路径无条件给每个MoE层加一项`GEMM(T,1,H)`，符合Qwen3.5的共享专家输出门控，却不符合Kimi Linear官方`y + shared_experts(identity)`实现；官方20个权重文件头也没有这项标量门控权重。新增模型配置`shared_expert_output_gate`，默认保持Qwen旧行为，M3显式关闭。前后端对比测试只改变该开关，验证延迟差恰等于shared-expert组件差，原逐层预算仍守恒。
- **输出标签误导**：M3虽为BF16/FP32权重、KDA+MLA混合器，原通用事件代码仍发Qwen专用`mixed_fp8_weight_components`和`hybrid_gdn_moe_kv`。现由实际模型精度与线性层类型选能力名；M3发`module_weight_components`和`hybrid_kda_mla_moe_kv`，没有量化scale时不发`scale_tile_colocation`。M1/M2的FP8/GDN标签保留。A2/A3 tiny engine事件测试只核对标签；不改物理时序或数值结果。

## 十一、DeepSeek V4 Flash稀疏路径与MTP边界（2026-09-25）

- **问题与原位置**：旧通用`hf_config_to_model_yaml.py`仅对`index_topk`发出未建模提醒，`ModelSpec`/算子后端若把V4当普通滑窗或V3.2 MLA，会漏掉逐层压缩KV、indexer全历史评分、随机选中页、FP32压缩器状态和Hyper-Connections。官方config的`compress_ratios`有44项，但主干只有43层；末项ratio0属于本轮不执行的MTP，若直接按全部项映射会错位或虚增一层。
- **证据与影响**：固定官方revision `60d8d70770c6776ff598c94bb586a859a38244f1` 的config/inference代码及46个Safetensors头覆盖69,187张量、159,609,485,896 B；MTP 1,575张量/3,593,787,756 B。主干43层为2个ratio0、21个ratio4、20个ratio128。FP4专家有打包I8物理字节及F8_E8M0 scale；前3层存在I64 token-ID hash表。把固定KV或expert dtype一刀切会显著错算每rank容量和HBF流量。
- **修复**：新增`deepseek-v4-flash-fp4`固定来源profile及30组模块账本；TP4×DP2/EP1每rank权重40,662,817,564 B，并明确这是不同于官方按expert-ID划分的研究分片。稀疏规格把window128、按ratio增长的压缩KV/indexer缓存、FP32累积态单列；A2/A3有限HBF路径区分顺序索引器读取、最多512个压缩项的选页访问、ratio128全压缩历史、脏状态回写与bounded DMA。成本后端单列压缩、索引、HC、稀疏注意力及转换预算；早期路由使用block hash派生的合成token identity，绝不宣称真实表命中。
- **验证与限制**：来源张量、dtype、scale、MTP排除和每rank容量按官方头逐项核对；本地小引擎、129-token压缩边界、超tile长prefill及约88k-token稀疏历史DMA波次测试通过。A0/A1缺独立稀疏存储路径时明确拒绝；prefix-on缺全状态快照时明确拒绝。选页均匀占用、FP32 cast/FP8 pack、FP4 B200计算效率仍为grade-D分析假设；尚无HBF实体或此模型真机误差保证，不能在主会话批准前称正式supported。

### M5原型的集中复核修正

- **MoE工作量倍率**：原`SparseAttentionLatencyBackend.estimate_step_latency`直接调用`_moe_layers_stratified`，而helper内部用`_scaled(1/L)`抵消普通调用方的层倍率；M5没有外层`_scaled(L)`导致43层的FLOPs、weight/activation bytes只记成1层，尽管延迟按43层计。现恢复外层倍率；独立矩阵几何算术检查总FLOPs恰为43层。
- **FP4存储与执行精度**：原模型把FP4专家权重的`nvfp4`存储dtype直接用于计算峰值，实际官方`fp4_gemm`先将BF16输入量化到FP8，是W4A8而非W4A4。新增`nvfp4_a8`计算口径：权重0.5 B/参数、激活1 B/元素、FP8吞吐上限，并单列动态量化/打包分析成本；权重账本仍保持原FP4+scale存储。Indexer的FP4 QAT另保留独立路径，不拿专家W4A8替代。
- **TP通信缺项与dtype**：原只收费每层attention/MoE两次集合通信；官方Indexer在top-k前还对ratio4层的稠密score做TP all-reduce，共21层。现按每请求`query_tokens×floor(end_pos/4)×2 B`计BF16 score payload，归约在score完成后、top-k前。官方RowParallelLinear/MoE显式把归约张量转FP32，普通86次集合通信按FP32隐藏维度字节计；通信仍使用同一common_fabric_v1。固定形状测试检查两类dtype、次数、字节与顺序。
- **压缩器部分状态与因果预算**：原ratio128每个decode token都读写整块512KiB FP32状态、每token都做完整pool；现非完成group只写新KV/score行4KiB，边界才读取完整512KiB池化并清空非重叠活态；ratio4重叠层按实际前后半状态更新/复制，prefill按完成组及最后partial状态计。近端缓存只占实际live slots，最大保留容量另列；脏页真实驱逐才产生HBF写回。Projection在依赖读取前，pool和score预算分别与状态/索引器primary访问重叠，score归约再top-k；window与selected核心水平按工作量分预算，保留总和。Indexer score/top-k采用明确的2MiB/stack可配置复用工作区，不把整段稠密score矩阵视为常驻。
- **压缩KV写读放置**：原`_append_history`把一请求一层的完整组写到`(request_id+layer)%8`单stack，随机选读却均摊到8个stack，凭空获得8路带宽。现缺失页只从原拥有stack分有界DMA波次读取并在消费后重用缓冲。极小冷例1个1KiB组严格从stack2读取1个4KiB物理页，不再变成8页/32KiB；长历史测试保持DMA波次上限。

以上修复只改变M5候选的科学结果，不改已运行M1/M2/M3/M4版本，也不代表M5获得B200/HBF真机校准或正式批量批准。

### M5同源复核的矩形评分与实际有界执行补正

前一批虽把score工作区写成2MiB/stack并拆出score/comm/top-k预算，实际没有把query分片落到执行路径，还把索引器score FLOPs按因果下三角求和，和源码先计算完整`q_len×completed_groups`矩形、TP归约后才mask的顺序不一致。对129-token从0开始的ratio4层，旧索引dot FLOPs为8,388,608，官方矩形应16,908,288；内存路径先append32组，却仍只把old_groups=0交给读取函数，漏了1,056,768 B索引key评分读取和2,097,152 B因果selected KV读取。

现由共享的`SparseRangeWork`按同一个内部token tile计算矩形score cell、causal窗口/selected位置和完成组；新组append后经有限缓存或原拥有stack的HBF再取，评分读所有本块已完成索引key，而注意力只读因果top-k项。后端与内存路径使用同一有界score query subtile计划，并为每片实际预约score计算、BF16 TP归约（含各片启动）、top-k和历史读取。context131072时每query score/top-k需68,608 B，16MiB全rank预留仅容244个query；500-query例实际执行244+244+12三个片，读3遍相应索引历史而非仅输出一个元数据上限。

多请求与内部prefill切片的依赖阶段费用按实际完成组数、矩形score cell、causalwindow/selected工作数分摊。混合decode例一请求未到pool边界、一请求恰到边界时，前者pool费为0、后者承担完整pool费；两个不同context的score费用按31:32而非1:1分配。矩形评分、因果读字节、有界实际分片与混合边界的直接测试通过；M1–M4及A0/A1执行路径仍不变。


## M5 冷压缩组读取覆盖修正（2026-09-25）

b032c4e的有限存储路径把top-k选中的位置总数当作有放回抽样，单query完整读取100个压缩组只估约63.4个不同组，低估HBF冷数据读取。这不是trace特异性。现在非indexer全量注意力读取全部可用组；indexer每query选择不同组，并按各压缩边界出现的组群累计未被选择的概率，得到因果query范围内的期望并集。固定population单query top-k严格等于k；小范围逐组合枚举和冷100组实际传输均验证。随机选择仍是无真实indexer分数时的明确研究假设，不代表真机测量。


## M6 CED/Engram 源语义与有限存储修正（2026-09-25）

M6初稿的FP4专家计算峰值、压缩latent与index key顺序、Engram权重/scale反量化及TP顺序、hash桶几何和共享candidate/top-k状态不完整。现固定W4A8、按数据依赖执行、weight/scale配对消费与BF16输出缓冲、48个官方不相交prime桶，以及有界候选/索引状态。经理补修两处：投影阶段不能凭seen标志跳过已被驱逐权重；候选未裁剪任何块时沿用同一页流量基线。42项相关检查通过，源text501382611408B和TP8最大rank64818563336B保持。候选值与页占用仍是明确解析假设，不等于真机实测。


## M8 TP8前馈工作区分片修正（2026-09-25）

TP1 GDN基础类用全局FFN intermediate_size预留临时张量，Dense TP8路径沿用后，将M8临时容量估成311296B/token、A2 tile320。实际列并行gate/up局部宽6656，两个hidden缓冲加局部gate/up与down输出应为124928B/token，保留118784B/stack尺度缓冲后tile798。仅修Dense子类并重生其账本，7项相关检查通过；M3/M7由更大的MoE scratch主导，实算旧值/tile1611与664不变。原M8 row59/2f回放保留历史，不批准该旧候选；新核心需要一次替代短pilot。


## M5/M6 A3稀疏选页的全缓存扫描修正（2026-09-25）

- **问题与位置**：研究分支 `TokenSim/hardware/sparse_moe_memory.py::_selected_compressed` 每次只需统计一个请求、一层的压缩KV驻留项，却遍历所有8栈 `cache.entries.values()`，包含其他请求、权重、hash/Engram和状态对象。A3的192GiB有限近端HBM可保留大量对象，使每层、每rank、每步的成本随全缓存对象数增长。原版TokenSim没有此新稀疏路径。
- **证据与影响**：服务器快照中M6 A3四条trace在约3小时仅推进0.48–1.83秒虚拟时间，远慢于同模型A2。冻结运行源码 `60e6482` 对原始traceA 776-token请求的A3首步已在该扫描花2.80秒；加入每rank 50,000个无关干净4KiB对象的本机CPU压力试验后，首个decode的8.08秒中7.77秒属于同一扫描。该压力试验只证明复杂度，不充当真实trace或模拟器科学输出。
- **修复**：有限LRU在插入、替换、驱逐、缩容和移除时通知轻量二级索引；索引只记每个 `(request_id, layer)` 当前实际驻留的压缩KV瓦片位置与字节。选页仍按原公式和顺序统计目标瓦片。LRU容量、淘汰顺序、缓存字节、物理页/链路队列、工作区、请求和token不变。
- **验证与边界**：A3 M5/M6原始请求首步的完整科学对象逐项一致；M5/M6受控缓存压力下首个decode的资源快照也逐项一致，未插桩本机CPU时间分别1.856→0.102秒、5.261→0.152秒。32项关联测试通过，包含替换、脏触碰、驱逐、缩容和请求释放。该局部倍率不能直接保证512格在三天内完成；运行中的冻结worker未热改或重启，后续版本替换与总预算由主任务决定。



## 新增跨rank空闲波模板的内存估算修正（2026-09-25）

- **问题与位置**：研究分支新增的 `TokenSim/hardware/memory_fabric.py::IdleWaveTemplatePool._estimate_bytes` 对每个新模板递归遍历所有预留对象，且对 NumPy 视图只计 `sys.getsizeof`，未计其底层页平面数组。不是原 TokenSim 的错误。
- **证据与影响**：M6 原始 traceA 的 776-token 首步中，递归估算调用约 499 万次、累计 8.75 秒；8-stack、8项读取波的旧收费 21,208 B，三类数组的有效载荷已有 98,304 B。缓存的 32 MiB 上限因此被低估，且重复 Python 遍历显著拖慢模拟。
- **修复**：按固定模板结构计容器与数组有效载荷，对每个冻结预留采用保守常数收费；资源事件直接累加预留字段，不再为每次预留建立临时字典；单一栈插入只复核该栈容量与峰值，工作区整体变化仍检查所有栈。LRU 容量/条目上限、物理队列、路由、token 与 trace 均未改。
- **验证与限制**：1/8/64项实际波的收费均覆盖逐对象加数组有效载荷的参考计数；34项相关测试通过。M5原始791-token首步科学输出逐项一致；M6原始776-token首步除模板命中/未命中诊断外，最大数值差 2.78e-17 秒。单次本机 CPU 耗时分别为 M5 2.60→1.76 秒、M6 16.11→13.19 秒；这是局部提速，不证明长 trace 或全 campaign 获得同样倍率。此修复只供未启动的未来版本，已运行 worker 不热改。


## 2026-09-27 第二阶段补充：本项目新代码与接入边界（不是上游原版缺陷）

- hbf_micro多依赖等待者重复登记，128-page汇合可造成回调/内存指数增长。修为唯一依赖边、剩余计数和arrival gate；增加大fan-in不变量测试。旧异常sweep作废保留，未用于表拟合。
- Phase1对K3 NoPE的推断需要纠正：官方checkpoint代码仍保存64维unrotated shared key，压缩布局为512+64=576；不能因NoPE直接删64维。新source锁与实现见research/hbf_micro_v2/sources。
- 新fast backend使用自己的模型能力合同，避免把Qwen3.8/K3误送旧generic算子路径；QSA index/tail容量与显式4-slot conv状态独立记账，coreKV不按index压缩率缩小。
- retain_step_log=False此前在无event sink时仍append，现按该开关执行；默认True的旧行为保持。新backend prefix-off才启用freed-block复用，默认旧分配顺序保持；完整traceA数值/步数/请求token数量完全一致，峰值RSS下降59.9%。
- 标准导出需要保留hbf_service_stats；不支持的MoE时延/负载细分用null，扩展了结果字段及可空类型，4请求实际导出检查通过。
- 快表混合队列仍有局部性失败区域，最大81.0%；不能把总体平均误差或大传输子集的低误差说成全部达标。FastGC是显式victim假设下的粗模型，正式32格未放行。

证据与完整限定：research/hbf_micro_v2/README.md、tables/heldout_final.json、evidence/profile_comparison.json。
