# 第五大板块：Recurrent / Hybrid Attention × Dense / MoE 消融实验（实验方案，存档）

- 来源：用户 2026-10-05 直接提供的方案全文；本文件为忠实记录。
- 命名：case ID 前缀 `ab5-*`（ablation block 5）。
- 状态：**Step 1 已完成**（四个 profile 已冻结并提交，node04 `ab5_dev_20261005` commit `388b999`；核算见 `ab5_ablation/profiles/PROFILE_ACCOUNTING.json`）。
- **2026-10-05 用户指令替换**：原 Case B "Linear-MoE A1B-7B" 经核查无公开权重，按用户要求换成 **`open-lm-engine/gdn-7b`**（有开源 bf16 权重）。2×2 结构不变：B 仍为 Pure recurrent + Sparse MoE。实际几何见 §3.2（已更新为该 checkpoint 的真实配置）。
- 本文件下方"记录员备注"仅为现场核查与执行待办，不改变实验定义。

- **2026-10-05 用户修订（5B 设计替换，最重要）**：5B 不再是 batch-1 串行 replay。改为标准 serving trace replay：四条现有 q4 计划（traceA/traceB/coder/thinking `_q4_root_v1`），`target_qps_node=4`、`open_loop=true`、continuous dynamic batching、scheduler=`continuous_fcfs_decode_priority_nonstarving_prefill`、`max_active_per_replica=256`、`max_step_tokens=8192`、`chunked_prefill=true`、`prefix_cache=false`、`block_tokens=16`、`max_context_tokens=131072`、`seed=0`；四模型统一 **TP=1 DP=8 PP=1 EP=1，total_gpus=8**；DP 分配 `stable_sha256_session_root_else_request_id_v1`；保留原 trace 的请求顺序、输入/输出长度、session/root 关系与 q4 到达时间戳；**不允许 batch=1 串行**。指令要求：先只生成 16 个 case 配置并逐项 config validation，不启动全量实验。
- 修订执行结果（2026-10-05）：16 个 DP8 case 已生成于 node04 `ab5_ablation/cases_dp8/`（绑定冻结树 commit `1714f494...`），`CONFIG_VALIDATION.json` **16/16 PASS、0 error**（校验包含 QPS/open_loop/动态批处理/TP1DP8、plan sha、DP8 稳定哈希分片守恒、smoke=前128行、全部绑定哈希、`code.commit==tree HEAD`）。生成器 `prepare_dp8.py`、校验器 `validate_dp8_configs.py` 在冻结树与私有归档 `cases_dp8/`；设计说明见归档 `docs/REVISED_5B_DP8.md`。**未启动任何正式 run。**
- 两个 batch-1 串行尝试（ab5-gdn2-thinking、ab5-gdn7b-thinking，`results_formal/`）已于 2026-10-05 23:12 停止，partial 输出保留并标记 superseded，不计入任何结果。原 batch-1 链路（plan.py、cases/AB5_MANIFEST.json、run_cases.py 批1模式）仅作历史保留。
- 宿主执行层仅做 allowlist 扩展（`static_p1/run.py` 三处 + `dp_bundle.py` 一处，接受 AB5 四模型 id 的 (tp,dp)=(1,8)），未改任何模拟物理语义。

---

## 1. 实验目的

验证两个结构因素分别如何影响 **decode TPOT 对上下文长度和 workload 的敏感性**：

- Factor A：Pure Recurrent ↔ Hybrid（Recurrent + KV Attention）
- Factor B：Dense FFN ↔ Sparse MoE FFN

四个实验组（2×2）：

| Case | Attention 结构 | FFN 结构 | 模型 |
|---|---|---|---|
| A (PD) | Pure recurrent | Dense | GDN2-1.3B |
| B (PM) | Pure recurrent | Sparse MoE | gdn-7b（open-lm-engine，原文替换） |
| C (HD) | 3:1 recurrent + KV attention | Dense | Qwen3.5-9B |
| D (HM) | 3:1 recurrent + KV attention | Sparse MoE | Ling-3.0-tiny |

- GDN2：0 个 KV-attention layer；gdn-7b：0 个 KV-attention layer（40 层全 GDN）。
- Qwen3.5-9B：约 24 GDN + 8 Full Attention。
- Ling-3.0-tiny：约 18 KDA + 6 MLA。
- C、D 均保持 3:1 recurrent : KV-attention。

## 2. 总体实验结构

| 实验 | 平台 | 用途 | 完整四 trace |
|---|---|---|---|
| 5A. Context Scaling | node04 RTX A6000 | 真实 GPU 验证 TPOT 是否随 context 增长 | 否 |
| 5B. Full Trace Ablation | CPU + TokenSimHBF | 四种真实 workload 的完整消融 | 是 |

**明确不做**：TP、DP、PP、EP、A1/A3 对比、HBM capacity sweep、HBF spill sweep、多节点、serving QPS sweep。
本板块一律 **TP=1、DP=1、PP=1、EP=1**。

## 3. 模型配置（四个 frozen profile）

### 3.1 GDN2-1.3B
```
model_id     = gdn2-1.3b
architecture = pure GDN2
layers       = 18
KV attention = 0
FFN          = dense
weight dtype = BF16
state dtype  = FP32
```
保持当前 M4 profile 的模型结构，不修改模型。

### 3.2 gdn-7b（open-lm-engine；2026-10-05 用户替换原 Linear-MoE A1B-7B）
来源：`open-lm-engine/gdn-7b` HF 仓库的**真实 config.json**（有 bf16 开源权重，3 个 safetensors 分片，total_size 13,538,078,176 B）：
```
model_id       = gdn-7b
architecture   = pure GatedDeltaNet（40 层全部 gated_deltanet）
KV attention   = 0
layers         = 40
hidden_size    = 1536
GDN            = num_k_heads 3 × head_k_dim 256 / num_v_heads 3 × head_v_dim 512, kernel 4, use_gate
experts        = 128
top_k          = 8（normalized_topk）
expert_ffn_dim = 256
shared expert  = shared_intermediate_size 1024（建模为 4 个 256 宽共享专家）
total params   ≈ 6.77B（核对：模型核算 6.7689B）
active params  ≈ 1.11B（核对：1.1066B）
weight dtype   = BF16（tied embeddings，无独立 lm_head）
state dtype    = FP32（decay_gate A_log/dt_bias 为 FP32）
```
Layer list：40×`L`（全部 GatedDeltaNet，不允许插入标准 attention）。
MoE routing 固定：`uniform_topk_counter_based_by_request_token_layer_seed0`（deterministic）。
内容哈希与转换脚本：`ab5_ablation/sources/hf_configs/gdn-7b-config.json`、`build_profiles.py::build_gdn7b`、`profiles/PROFILE_ACCOUNTING.json`。

### 3.3 Qwen3.5-9B
```
model_id    = qwen3.5-9b
layers      = 32
GDN layers  = 24
attention   = 8
ratio       = 3:1
FFN         = dense
weight dtype= BF16
state dtype = FP32
KV dtype    = BF16
```
**不得使用 Qwen3.5-35B-A3B 的旧 profile**；这是新的 9B dense profile。

### 3.4 Ling-3.0-tiny
```
model_id     = ling-3.0-tiny
layers       = 24
KDA layers   = 18
MLA layers   = 6
ratio        = 3:1
experts      = 128
top_k        = 8
shared expert= 1
total params ≈ 7.9B
active params≈ 1.3B
weight dtype = BF16
state dtype  = FP32
KV dtype     = BF16
```

## 4. 实验 5A：A6000 Context Scaling

### 4.1 硬件
node04：RTX A6000 48GB × 1；TP=DP=PP=EP=1。
**开始前必须先修复 node04 当前的 NVIDIA driver/NVML mismatch；验收条件：`nvidia-smi` 正常显示 A6000 后才能启动实验。**

### 4.2 测试输入
不用四条 trace；构造固定长度 prompt，context L = {1024, 4096, 8192, 16384, 32768, 65536}（1K/4K/8K/16K/32K/64K）。
每个 prompt：prefill 完成后 `decode_steps = 512`、`batch_size = 1`；**禁止 EOS 提前停止**，强制执行完整 512 个 decode steps。

### 4.3 测量方法
- 每个 (model × context)：1 次 warm-up + 3 次正式测量 → 4×6×3 = **72 个正式 GPU measurements**。
- 每次：prefill → decode 512 tokens → 丢弃前 32 个 decode token → 统计后 480 tokens。
- CUDA timing：`torch.cuda.Event` + `torch.cuda.synchronize()`；**不用 Python wall-clock 作主 timing**。

### 4.4 记录字段（每个 context 保存）
```
model, context_length
prefill_ms
decode_total_ms, decode_tokens
mean_TPOT_ms, p50_TPOT_ms, p95_TPOT_ms, p99_TPOT_ms
gpu_memory_allocated, gpu_memory_reserved, peak_gpu_memory
recurrent_state_bytes, kv_cache_bytes
expert_count, active_experts
```
MoE 额外记录：`expert_ids_per_step`、`unique_experts_per_step`、`expert_weight_bytes_touched`。

### 4.5 5A 主结果
NTPOT(L) = TPOT(L) / TPOT(1K)。主表（每模型一行）：

| Model | 1K | 4K | 8K | 16K | 32K | 64K |
|---|---:|---:|---:|---:|---:|---:|
| GDN2 | 1.00 | | | | | |
| gdn-7b | 1.00 | | | | | |
| Qwen3.5-9B | 1.00 | | | | | |
| Ling-3.0-tiny | 1.00 | | | | | |

主图：x=context length，y=normalized TPOT，4 条曲线。
第二张图：x=context length，y=memory/state bytes（分别画 recurrent state、KV cache）。

## 5. 实验 5B：TokenSimHBF 四 trace 完整消融

### 5.1 硬件模型
固定单 GPU：`GPU = 1 × B200`；TP=DP=PP=EP=1。
**不再使用 B200×8、TP2×DP4、TP1×DP8 等过去配置。**

### 5.2 Storage 配置
四模型使用完全相同的 **A3 profile**：
```
HBM capacity    = 192 GiB
HBF capacity    = 4 TiB
HBF stacks      = 8
controller SRAM = 320 MiB
page size       = 4 KiB
```
本板块要求：weights / recurrent state / KV cache / expert weights **全部在 HBM**（四模型都足够小）。
**不允许 HBF spill 参与主结果。**
每个实验完成后检查：
```
h2f_read_bytes, h2f_write_bytes, physical_page_read_bytes, physical_page_write_bytes
```
要求 = 0（或仅初始化噪声）。若某 case 出现实际 HBF traffic，该 case **不进入第五板块正式数据**。

## 6. 四条 trace（直接复用现有正式 trace，不修改 token distribution）

| trace | requests | input tokens | output tokens | max input | max output | max total |
|---|---:|---:|---:|---:|---:|---:|
| traceA | 43,058 | 100,382,715 | 18,535,289 | 89,286 | 8,000 | ≈89,968 |
| traceB | 172,800 | 158,029,113 | 15,833,228 | 66,446 | 8,192 | ≈68,606 |
| coder | 43,011 | 247,212,429 | 34,763,950 | 25,777 | 35,031 | ≈41,865 |
| thinking | 10,812 | 51,496,311 | 39,472,157 | 51,622 | 75,990 | ≈76,132 |

## 7. 5B 不使用 QPS：trace-driven batch-1 replay（本组最关键配置）

不使用：node QPS=4、open-loop 多请求调度、dynamic batching。
统一：`max_active_requests = 1`、`batch_size = 1`；按 trace 顺序逐请求串行执行（Request i 完成后才做 i+1）。
arrival timestamp **不参与性能计算**；保留：input length、output length、session/root 关系、request order。
目的：消除 QPS、queueing、batch composition、DP load balancing、scheduler interference；测纯
**Model Architecture × Workload Shape**。

## 8. TokenSimHBF 公共参数（四模型相同）

```
GPU = B200, GPU count = 1
TP = DP = PP = EP = 1
max_active_per_replica = 1
prefix_cache = false
block_tokens = 16
max_context_tokens = 131072
seed = 0
initial KV = empty; initial recurrent state = zero; initial hot cache = empty
weights = prepositioned in HBM
```
MoE routing：`uniform_topk_counter_based_by_request_token_layer_seed0`（两个 MoE 模型同一 routing generator）。

## 9. 正式实验矩阵

4 models × 4 traces = **16 full experiments**：

| Model | traceA | traceB | coder | thinking |
|---|---|---|---|---|
| GDN2-1.3B | ✓ | ✓ | ✓ | ✓ |
| gdn-7b | ✓ | ✓ | ✓ | ✓ |
| Qwen3.5-9B | ✓ | ✓ | ✓ | ✓ |
| Ling-3.0-tiny | ✓ | ✓ | ✓ | ✓ |

建议 case ID：`ab5-gdn2-tracea`、`ab5-gdn2-traceb`、`ab5-gdn2-coder`、`ab5-gdn2-thinking`；`ab5-gdn7b-*`；`ab5-qwen35-9b-*`；`ab5-ling3-tiny-*`。

## 10. 每个 TokenSimHBF case 输出字段

- TPOT：`mean_tpot_ms, p50_tpot_ms, p95_tpot_ms, p99_tpot_ms`
- Attention state：`recurrent_state_read_bytes, recurrent_state_write_bytes, kv_read_bytes, kv_write_bytes, kv_peak_bytes`（全部再计算 bytes/output token）
- Dense/MoE：`ffn_weight_read_bytes, expert_weight_read_bytes, active_experts_per_token, unique_experts_per_step, expert_union_size`
- HBM：`hbm_read_bytes, hbm_write_bytes, hbm_read_bytes_per_output_token, hbm_write_bytes_per_output_token`
- HBF sanity check：`h2f_read_bytes, h2f_write_bytes, physical_page_read_bytes, physical_page_write_bytes`（期望 0）

## 11. 数据处理：归一化

绝对 TPOT 不跨模型比较；每个模型单独归一化，固定 **traceB = baseline**：
R_{m,t} = TPOT_{m,t} / TPOT_{m,traceB}（每个模型 traceB = 1.000）：

| Model | traceB | traceA | coder | thinking |
|---|---:|---:|---:|---:|
| GDN2 | 1.000 | | | |
| gdn-7b | 1.000 | | | |
| Qwen3.5-9B | 1.000 | | | |
| Ling | 1.000 | | | |

## 12. Workload Sensitivity 指标

S_m = max_t TPOT_{m,t} / min_t TPOT_{m,t} − 1 → 四个值 S_GDN2 / S_LinearMoE / S_Qwen / S_Ling。**这是本板块核心 quantitative result。**

## 13. 2×2 factor effect（最终直接报告这五个数字）

记 PD=GDN2、PM=gdn-7b、HD=Qwen3.5-9B、HM=Ling-3.0-tiny：
```
E_MoE^Pure   = S_PM − S_PD      （Pure recurrent 下的 MoE effect）
E_MoE^Hybrid = S_HM − S_HD      （Hybrid 下的 MoE effect）
E_KV^Dense   = S_HD − S_PD      （Dense 下的 KV-attention effect）
E_KV^MoE     = S_HM − S_PM      （MoE 下的 KV-attention effect）
I            = S_HM − S_HD − S_PM + S_PD   （Interaction）
```

## 14. 最终图表（固定四张）

- **Figure 5-1** Real A6000 Context Scaling：x=context length，y=normalized TPOT，四模型曲线。
- **Figure 5-2** Four-trace TPOT sensitivity：x=traceB/traceA/coder/thinking，y=normalized TPOT，四模型曲线。
- **Figure 5-3** Memory traffic decomposition：每模型 stacked bar（recurrent state bytes/token + KV bytes/token + FFN/expert weight bytes/token），每 trace 一组。
- **Figure 5-4** 2×2 sensitivity summary：四柱（PD/PM/HD/HM），纵轴 S_m；旁附 E_KV_dense、E_KV_moe、E_MoE_pure、E_MoE_hybrid、interaction I。

## 15. 实验总量

| 部分 | 数量 |
|---|---:|
| A6000 context sweep | 4×6×3 = 72 measurements |
| TokenSim full trace | 4×4 = 16 full cases |
| 总计 | 88 |

真正耗 CPU 的是 **16 个 TokenSimHBF full-trace**；A6000 的 72 个是小规模 microbenchmark。

## 16. 执行顺序

```
Step 0  修复 node04 NVIDIA driver（验收：nvidia-smi 正常显示 A6000）
Step 1  建立四个 frozen model profiles
Step 2  先跑 A6000 1K/16K/64K 三个点，确认四模型能正常运行
Step 3  补齐六个 context length × 四模型（72 次测量）
Step 4  TokenSimHBF 先跑四模型 × thinking（4 个 smoke/full cases）
Step 5  检查 HBF traffic = 0、state/KV/expert counters 正常
Step 6  补齐剩余 12 个 full-trace
Step 7  统一生成 Figure 5-1～5-4
```

---

## 记录员备注（现场核查 2026-10-05，不改变实验定义）

1. **node04 NVML mismatch 仍存在（Step 0 未做）**：`nvidia-smi` 直接报 `Failed to initialize NVML: Driver/library version mismatch`；内核模块 580.173.02 vs 用户态 580.178.04。既有绕过物在 `/mnt/n0n1/kyb/nvidia580173/lib`（同版本用户态 NVML + nvidia-smi）。按方案验收条件，需先让 `nvidia-smi` 正常工作再启动 5A；修复方式（重装匹配用户态库或其它）执行时再定，不动共享服务器上他人任务。
2. **Step 1 已完成**：四个 profile 冻结于 node04 `ab5_dev_20261005` commit `388b999`（gdn2-1.3b-pure 1.4501B；gdn-7b 6.7689B/1.1066B active；qwen3.5-9b 8.9535B；ling-3.0-tiny 7.7964B/1.2847B active）；核算与来源见 profiles/PROFILE_ACCOUNTING.json。
3. **5B 的服务模式（batch-1 串行 replay）与既往 open-loop QPS 模式不同**：现有 `static_p1.run` 会校验 `target_qps_node ∈ {0.5..64}` 且为 open-loop 调度；batch-1 串行（到达时间不参与）需要在 case/runner 中新增/确认一种 replay 模式，并保持科学语义只在宿主侧实现。
4. **5A 运行栈待定**：四个模型在真实 GPU 上的推理（prefill + 512 decode、强制无 EOS）需要选定框架（vLLM 0.24 是否支持这些新结构待验证，或许需 transformers 直跑）；权重文件在 node04 的落盘位置（/mnt/n0n1/kyb/models）执行时确认。
5. **5B 输出字段与现有 counter 的映射**：如 `recurrent_state_*` ↔ 现有 `logical_state_*`/`logical_conv_state_*`，`hbm_read/write_bytes` 需确认 A3 内存模型是否直接计 HBM array 字节；字段名以最终 runner 导出为准，不改变统计口径。
6. 本方案**不涉及发布/上传动作**；结果完成后是否打包到私有 GitHub 由用户届时决定。
