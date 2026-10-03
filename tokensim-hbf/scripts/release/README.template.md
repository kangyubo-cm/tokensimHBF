# tokensimHBF

**面向模型结构、KV缓存与HBF多级内存研究的LLM推理服务模拟器。**

tokensimHBF 基于 TokenSim 的离散事件仿真框架，在保留连续批处理、并行执行和算子表基础的同时，扩展模型/state表达、可配置内存层次、HBF语义与细粒度成本观测。你可以在同一段trace上更换模型、硬件与存储方案，再沿着请求、批次、算子和字节流量解释结果。

**2026.09研究预览 · 本地快照**。项目展示名为tokensimHBF；现有源码目录`tokensim-hbf`、Python包`TokenSim`与`benchmark.py`入口保持不变。

[可视化发布页](docs/release/index.html) · [使用指南](docs/release/user-guide.md) · [真机验证](docs/release/validation.md) · [相对原版的改进](docs/release/design-review.md) · [模拟器选型](docs/release/choosing-a-simulator.md) · [发布说明](docs/release/release-notes.md)

## 为什么使用tokensimHBF

- **把结构差异算进去。** 显式head_dim、GQA/MLA、逐层mixer与FFN，以及滑窗/混合/线性attention的KV与递推state分别描述，避免把不同模型都套成同一Transformer公式。
- **把存储方案拆清楚。** 派生设备、张量驻留、介质带宽/延迟、接入链路和KV卸载路径分别配置，支持HBF/SSD成对对照。
- **把成本追到来源。** 算子表、插值、外推与分析式回退都有记录；导出每请求、每步、KV块、组件时间和字节流量，定位排队与计算之间的因果链。
- **把验证放进工作流。** 核对实际到达和KV容量，区分独立校准与端到端评估，保留失败样本与测量环境限制。

模型结构支持与真机性能校准是不同层次。当前24个顶层模型YAML包含Dense/MoE、MLA及若干混合/递推结构；后几类仍有分析式近似，需要目标场景验证。

## 相对TokenSim，新增和改进在哪里

| 层次 | TokenSim已有基础 | tokensimHBF的增量 |
| --- | --- | --- |
| 服务执行 | 连续批处理、分页KV、抢占、并行布局 | 可选scheduled本地KV语义、恢复/回收修正、更细步骤与请求导出 |
| 模型 | main的模型目录、Dense/MoE等能力 | MLA、显式head_dim、逐层混合、线性递推state与HF配置导入 |
| 硬件/存储 | 设备/拓扑目录、Mooncake/SSD；hbf分支的HBF层 | 通用硬件派生、张量放置与接入配置、HBF/SSD语义一致性 |
| 计算成本 | 测量表与分析式后端 | 矩形attention、query形状分发、服务图协议、分层ragged测量域 |
| 可信度 | 原版测试与论文特定范围的验证 | 可复现运行清单、实际资源门禁、环境资格、完整误差与归因 |

这些增量建立在上游贡献之上。针对固定main/hbf版本的具体代码评议、修复依据及本项目自身测试问题，见[设计评议](docs/release/design-review.md)。本项目没有进行同一平台下对所有模拟器的完整跑分，不宣称在所有维度优于上游。

## 可复核的真机结果

范围：**Qwen3-8B BF16 · 单张RTX A6000 · vLLM0.24.0 · 10个场景 · 3750条计划 / 3749条成功匹配**。

| 指标 | 场景均值的平均绝对相对误差 |
| --- | ---: |
| TTFT | **2.24%** |
| TPOT | **2.12%** |
| E2E | **1.95%** |
| 输出吞吐 | **0.21%** |

先对每个场景取误差绝对值，再等权平均；这是均值指标误差，不是逐请求MAPE或最大误差。逐请求MAPE、全部分位数和残差公开在验证报告中。

![10个场景的均值及吞吐误差](docs/release/assets/accuracy-overview.svg)

thinking的TTFT P90误差由本工程前期适配版本的+15.88%降至**+0.28%**，另一轮真机对照为**−0.43%**。改进来自注意力成本模型的插值边界与独立分布采样，服务常数没有按真实P90重新拟合。

**边界同样明确：** 当前并非每项都在5%内；traceB有1条真实断流，保留其失败状态。本轮完整真机对齐是GPU本地KV serving路径，不是HBF实体硬件，也不覆盖所有模型与GPU。测量存在实际功率/温度/DVFS条件。[方法、完整结果与证据](docs/release/validation.md)。

## 快速开始

模拟在CPU上运行，不需要目标GPU集群。当前WSL工程使用已有Python 3.12环境：

```bash
cd /home/kyb/HBFidea/tokensim-hbf
PY=/home/kyb/HBFidea/.venv/bin/python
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

这个小例子验证使用流程；有缺表时会明确使用分析式估计，不是H100性能保证。带时间戳trace按记录到达，速率调整使用trace缩放参数。

另一份完整代码快照可用Python 3.12创建环境，再安装`requirements.txt`与`setuptools<81`。安装、新模型导入、硬件派生、HBF/SSD成对实验和本次实测复现见[完整使用指南](docs/release/user-guide.md)。当前尚无公开tokensimHBF下载地址，不应把上游仓库当作本项目安装包。

## 配置与观测入口

| 内容 | 位置 |
| --- | --- |
| 模型结构 / 负载和SLO | `data/models/` / `data/psla/` |
| 设备、派生、分层与拓扑 | `data/devices/`、`data/clusters/`、`data/topologies/` |
| KV传输 / HBF与SSD | `data/kv_transfer/`、`scripts/hbf/make_configs.py` |
| 算子测量与来源 | `data/operator_data/`、`scripts/collect/` |
| 每请求与每步结果 | `--export_requests` / `--export_steps` |
| 真机计划、原始数据、校准工具 | 工作区相邻`validation/realhw/` |

`scheduled`目前限本地KV；KV传输连接器使用`eager`。默认上游行为保留，测量包/图捕获/服务参数按目标协议显式选择。[结构与状态](docs/modeling-extensions.md) · [HBF与多级内存](docs/hbf.md) · [算子模型](docs/operator-latency-model.md) · [并行](docs/parallelism.md)。

## 什么时候用哪一个模拟器

- **TokenSim**：上游基线、已支持的常规服务与并行问题。
- **tokensimHBF**：模型/state、HBF/多级内存、配置派生与成本归因。
- **LLMServingSim 2.0**：复杂异构、算子DAG、分离式服务与通信竞争。
- **Vidur**：部署容量和服务配置扫描。
- **Accel-Sim / gem5 / Ramulator 2.0 / MQSim**：分别面向GPU、CPU/SoC、DRAM与SSD内部机制，需要与服务层衔接。

选择取决于要改变的机制，而非框架大小或某篇论文的平均误差。[完整比较与使用推荐](docs/release/choosing-a-simulator.md)。

## 验证与发布边界

最后一次运行时验证：**277项完整测试通过，8/8 main对照已有字段一致**。测试日志与对照在工作区`validation/runs/wave_fix_20260924/`。本次发布资料新增的4个使用示例均实跑成功，各完成20请求；它们是功能冒烟，不替代性能校准。

```bash
"$PY" -m unittest discover -s tests -v
```

特殊架构时延、动态链路竞争、完整MTP/投机、多模态、NAND内部机制等仍有边界。新配置的可运行性不等于精度保证；使用同一个模拟器做A/B比较，也应检查合理参数扰动是否改变结论。

## 来源与引用

请引用[TokenSim论文](https://arxiv.org/abs/2503.08415)，并按使用范围引用[HBF Sucks?](https://arxiv.org/abs/2608.11668)。保留SimPy、NVIDIA AIConfigurator等贡献归属。当前为本地未提交研究快照，未新建公开仓库、tag或替换许可声明。[发布说明与引用信息](docs/release/release-notes.md)。
