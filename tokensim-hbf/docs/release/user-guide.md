# tokensimHBF 使用指南

[发布入口](README.md) · [验证方法](validation.md) · [选型建议](choosing-a-simulator.md)

## 1. 先确定实验属于哪一类

| 实验目的 | 建议起点 | 结果应如何表述 |
| --- | --- | --- |
| 学习、检查输入和配置 | 附带的小trace，默认算子后端 | 功能运行结果 |
| 复现实测对照 | 本指南的具名A6000配置、v6测量包、原计划 | 在所列模型/软件/硬件/负载范围内的验证 |
| 换GPU、容量、带宽或模型结构 | 对应模型/设备目录；缺表时明确分析式回退 | 带参数来源与假设的预测 |
| HBF与SSD、多级内存比较 | 成对配置、相同trace与准入策略 | 设计空间实验；不能称HBF硬件实测 |

先跑小样本确认单位、模型能否放下以及是否真的发生缓存压力，再扩大负载。只运行没有填满缓存的例子，不能说明卸载或抢占机制已验证。

## 2. 环境与安装

模拟器在CPU上运行，无需目标GPU；重新采集算子和进行真机验证才需要GPU。当前已验证的本地模拟环境为Python 3.12。

现有WSL工作区直接使用已有环境：

```bash
cd /home/kyb/HBFidea/tokensim-hbf
PY=/home/kyb/HBFidea/.venv/bin/python
"$PY" benchmark.py --help
```

在另一份**已经取得的完整代码快照**中安装：

```bash
cd /path/to/tokensim-hbf
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt 'setuptools<81'
PY="$PWD/.venv/bin/python"
```

`setuptools<81`用于当前SimPy 4.0.2依赖的`pkg_resources`。本地路径与通用安装路径二选一，不必重建现有环境。当前没有可复制的公开tokensimHBF下载地址，不要用上游TokenSim的clone命令冒充本项目安装。

## 3. 第一次运行：固定trace，查看请求与步骤

以下命令在代码根目录执行：

```bash
"$PY" benchmark.py \
  --batching paged-attn --block_size 16 --random_seed 0 \
  --workload_type qwen_jsonl --dataset_path dataset/qwen_example.jsonl \
  --request_count 20 --qps 1 \
  --model data/psla/qwen3-32b.json \
  --cluster data/clusters/8_h100/tp8.json \
  --decode_attention_grouping ragged \
  --export_requests --export_steps \
  --results_path results/release-quickstart
```

这里是在CPU上模拟8张H100，不是申请8张GPU。缺失算子可能走分析式回退，输出会记录来源；这个小例子证明使用流程可跑，不是H100性能保证。

带时间戳的trace按记录到达，`--qps`不会覆盖它。要调整到达时间，用`--trace_timestamp_scale`或`--trace_target_qps`；不要把文件名的`x4/x8`直接理解为4倍/8倍QPS，具体含义以计划时间戳为准。

## 4. 同一trace更换模型或硬件

模型与集群是独立参数：

```bash
"$PY" benchmark.py \
  --batching paged-attn --block_size 16 --random_seed 0 \
  --workload_type qwen_jsonl --dataset_path dataset/qwen_example.jsonl \
  --request_count 20 --qps 1 \
  --model data/psla/qwen3-8b.json \
  --cluster data/clusters/1_a6000/h1.json \
  --decode_attention_grouping ragged \
  --export_requests --results_path results/release-model-swap
```

这仍是功能示例。不能将8B/A6000服务校准常数直接套到32B/H100，或因某个框架的表更快就换表。

### 新模型

1. 取得目标模型的HF `config.json`，先核对层数、attention/KV heads、显式head_dim、dtype与混合层结构。
2. 生成模型描述：

```bash
"$PY" scripts/hf_config_to_model_yaml.py ./my_hf_config.json \
  --model-id my-model --alias My-Model --out data/models/my-model.yaml
```

3. 新建引用`"model": "my-model"`的PSLA文件，参照`data/psla/`中的负载/SLO结构。
4. 阅读转换器写入的`notes`，核对参数量、KV/state字节与每层mixer/FFN。结构能表达不等于已精确模拟新kernel。
5. 匹配算子数据；缺失部分保留分析式标记，再做目标场景验证。

支持的描述包括MHA/GQA/MQA、MLA、Dense/MoE、滑窗与逐层混合，以及GDN/KDA/Mamba等递推状态形式。后几类的性能主要仍含分析式近似，不宣称全部已真机校准。

### 新硬件与分层存储

可写`data/devices/*.yaml`，通过`base_device`派生；也可在cluster中加入`hardware_overrides`。容量、带宽、算力、互连、预留空间、`memory_tiers`、`placement`与`attach`都应显式记录来源。

派生设备没有自有测量时，可能借用祖先表再按分析式比值缩放；这是推演。`attach`当前按链路带宽/数量与共享数估算，不是任意动态链路队列模型。详见[HBF与内存层次](../hbf.md)和[结构扩展](../modeling-extensions.md)。

## 5. 成对比较HBF与SSD

生成相同近端配置、相同远端容量的对照：

```bash
"$PY" scripts/hbf/make_configs.py \
  --cluster data/clusters/8_h100/tp8.json --preset HBF1 \
  --out results/release-hbf-config

for TIER in hbf ssd; do
  "$PY" benchmark.py \
    --batching paged-attn --block_size 16 --random_seed 0 \
    --workload_type qwen_jsonl --dataset_path dataset/qwen_example.jsonl \
    --request_count 20 --qps 1 \
    --model data/psla/qwen3-32b.json \
    --cluster results/release-hbf-config/cluster.json \
    --kv_transfer_config "results/release-hbf-config/$TIER.json" \
    --kv_allocation_mode eager --decode_attention_grouping ragged \
    --export_requests --results_path "results/release-hbf-$TIER"
done
```

预设是设计起点，`--memory-gib`、`--memory-tbs`、`--offload-gib`、读写带宽/延迟和`--offload-protocol`均可覆盖。小trace很可能没有足够的远端读取，不能据此宣布HBF更快或更慢。正式实验应同时检查近端容量、远端读写字节、命中和传输等待，并做负载/参数敏感性分析。

**两个不同概念**：`memory_tiers + placement`表示张量驻留在哪一层；Mooncake的HBF tier表示KV保存/恢复的卸载路径。不要将两者当成同一操作重复计价。

## 6. 调度模式怎么选

| 设置 | 用途 | 边界 |
| --- | --- | --- |
| `--kv_allocation_mode eager` | 保持上游基线行为；KV连接器/卸载实验 | 默认模式 |
| `--kv_allocation_mode scheduled` | 本地KV按步分配、前缀/生成状态恢复、vLLM式回收 | 当前仅支持本地NoopConnector；不能直接和KV传输连接器联用 |
| `--decode_attention_grouping ragged` | 整个异质decode batch按一次attention计价 | 依赖匹配的profile或明确近似 |
| `--cuda_graph_sizes vllm` | 使用所记录的vLLM捕获大小 | 不是所有框架/版本的通用设置 |
| `--latency_backend analytical` | 无实测的新结构/新设备估算 | 不等价真机验证 |

初始准入、输出与每步开销默认或校准值必须记录。不要通过给某条trace单独乘系数来达到验收线。

## 7. 复现本次真机对照

此步骤使用工作区保存的真实记录，不重新占用GPU。验证工具位于代码目录的相邻`validation/realhw/`，单独拷贝源码而不拷贝验证数据时不能运行此命令。

```bash
cd /home/kyb/HBFidea
.venv/bin/python validation/realhw/evaluate.py \
  --real-root validation/realhw/runs/qwen3-8b --variant release-reproduction \
  --cluster data/clusters/1_a6000/vllm024_qwen3_8b_independent_calibrated.json \
  --jobs 4 --arrival-mode observed --threshold-percent 5 --require-pass -- \
  --admission_lag_steps 1 --cuda_graph_sizes vllm \
  --decode_attention_grouping ragged --operator_backend vllm_runtime_v6 \
  --kv_allocation_mode scheduled \
  --output_delay_ms 13.791 --output_delay_per_running_us 136.881
```

当前严格全项验收会返回`2`，因为残余指标与真实失败样本仍保留；执行失败是`1`。省略`--require-pass`只改变诊断命令退出策略，不会让数据“全部达标”。`--reuse`表示重比历史结果，不证明当前源码生成了它们。

重新做真机实验时，使用相同计划、输出长度、prefix关系和实际发送时间；先记录实际KV块数和环境状态，再比较。当前回放客户端的词表token范围按Qwen3设置，新模型需要适配并核对，不能不加检查地用于另一词表。

## 8. 看哪些输出

| 文件/字段 | 回答的问题 |
| --- | --- |
| `result_<qps>.json` | 吞吐、资源、调度、算子和连接器汇总 |
| `requests_<qps>.jsonl` | 每个请求的TTFT/TPOT/E2E、前缀命中、重算 |
| `steps_<qps>.jsonl` | 每步的请求ID、token/context、KV占用、运行/等待队列、组件耗时 |
| `queue_before_first_step`等分解 | 首token慢在准入、计算还是等待 |
| `operator_match_type_counts`、`missing_shapes` | 哪些来自测量、插值、外推或分析式 |
| `hardware_devices`、`simulation_config` | 实际生效的设备、容量与服务参数 |
| `mooncake_*_{read,write}_{blocks,bytes}` | HBF/SSD是否真的被访问，有无读写不对称 |
| 能耗/访存输出 | 所选模型下的成本分解；本次误差汇总没有给能耗作统一精度背书 |

请求时延单位是秒；组件名`*_us`为微秒；容量和流量应按字段单位解释，不混用GB/GiB。先核对请求是否全部完成、输入/输出长度和实际资源是否一致，再看小数点后的误差。

## 9. 常见误区

- 改`--qps`却没有改变有时间戳trace的速率：使用trace缩放参数。
- GPU还没填满就研究容量收益：增加持续负载并观察KV峰值/抢占，不能只凭吞吐结论。
- 新模型跑通就称“准确支持”：结构测试、kernel数据与端到端验证是不同层次。
- 把任意内存层的带宽改成HBF数值就称HBF：还要定义驻留位置、接入链路、读写和保存/恢复语义。
- 新硬件复用旧表还标实测：保留派生与分析式来源。
- 把单次低频判作热降频，或复测接近判作无环境误差：查看温度、Pstate、功率上限与原因位；缺失字段保持未知。

详细技术入口：[模型与硬件扩展](../modeling-extensions.md)、[算子模型](../operator-latency-model.md)、[Mooncake](../mooncake.md)、[并行](../parallelism.md)。
