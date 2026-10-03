# tokensimHBF · 2026.09 研究预览发布说明

日期：2026-09-24。状态：本地研究快照，可以开展已声明范围内的实验；不是所有组合均已校准的稳定精度承诺。

## 本次发布的核心价值

- **模型结构**：显式head_dim、GQA/MLA、逐层mixer/FFN及混合/线性attention状态描述；目录包含24个顶层模型YAML。
- **内存研究**：派生设备、张量放置、介质与接入参数、HBF/SSD成对配置；把媒体速度和系统路径分开。
- **成本可追踪**：算子表、分析式回退、测量域、分层profile和每步请求/字节/时间导出。
- **正确性修复**：HBF命中与异步语义、模型字节数、本地KV恢复与回收、单query和矩形attention计价。
- **验证工作流**：实际到达对齐、真实KV容量核对、样本完整性、独立单步校准、环境状态与完整失败项记录。

## 本次结果

10组成功匹配样本的场景均值平均绝对相对误差：TTFT 2.24%、TPOT 2.12%、E2E 1.95%；吞吐0.21%。thinking TTFT P90为+0.28%，另一轮真机对照为−0.43%。277项完整测试通过，8项main对照已有字段一致。

这是Qwen3-8B/A6000/vLLM0.24的结果。逐请求误差、未通过项、失败样本、测试协议和环境限制见[完整验证报告](validation.md)，不要把这里的汇总值直接应用于HBF实体设备或未测模型。

## 兼容性与命名

| 项目 | 决定 |
| --- | --- |
| 展示名称 | **tokensimHBF** |
| 现有代码目录 | 保持`tokensim-hbf`，不破坏工作区路径 |
| Python包 / 入口 | 保持`TokenSim` / `benchmark.py` |
| 原版对照默认值 | 默认`eager`与原有分桶逻辑保留；新行为显式选择 |
| 当前实测配置 | `vllm_runtime_v6`，仅用于匹配的运行协议与几何 |
| HBF/KV连接器 | 当前使用`eager`；`scheduled`暂限本地KV |
| 上游状态 | 本地pending merge和未提交工作树保留；没有推送、tag或公开下载地址 |

`vllm_runtime_v3/v4/v5`等是历史实验候选，不能挑各场景最佳结果拼接成发布成绩。尤其v4曾导致覆盖回退和明显退化，未采用。

## 已知限制

1. 混合/线性attention、MLA代理、混合权重dtype等的表达与结构测试，不等于全部有真机性能验证。
2. 异步调度仍是显式近似；特殊框架策略需要匹配版本和重新验证。
3. 动态共享链路竞争、DSA/indexer、完整MTP/投机、多模态视觉、逐模块混合精度等尚未完整建模。
4. HBF参数是模型输入；未提供HBF实体硬件的端到端精度证据，也未模拟完整NAND/FTL内部机制。
5. 当前10组不是所有统计项都在5%内；traceB含一个真实断流样本，保留其失败状态。
6. 测量存在DVFS/功率/温度条件；旧记录缺少完整限制原因，不能从重复性推出没有系统偏差。

## 快照与复现

[发布清单](evidence/release-manifest.json)记录数据来源、对比基线和文件身份；[代码身份清单](evidence/code-manifest.sha256)覆盖声明的运行时/配置/使用中的测量包。因为当前未提交，不能仅凭Git HEAD识别全部本地改动。证据汇总不包含模型权重，也不是完整实验数据发行包。

图表由`scripts/release/build_release.py`从保存的汇总JSON生成。更换结果后应重新生成图表和数字，而不是手工修改展示。

## 来源与引用

请保留上游与第三方贡献归属。本项目没有新增或替换代码许可声明，也没有把上游代码改名后声称独立原创。

- [TokenSim论文](https://arxiv.org/abs/2503.08415)与[代码](https://github.com/pku-lemonade/TokenSim)。
- [HBF Sucks?论文](https://arxiv.org/abs/2608.11668)及其HBF分支，为HBF扩展的来源。
- SimPy；NVIDIA AIConfigurator的算子数据/采集基础，以及对应数据包记录的其他来源。

研究中应同时说明：使用tokensimHBF的本地快照日期、模型/设备/并行/工作负载、实际修改内容、算子来源与分析式假设，以及目标范围的验证结果。没有公开DOI或发布commit时，不要编造一个。

```bibtex
@misc{wu2025tokensim,
  title={TokenSim: Enabling Hardware and Software Exploration for Large Language Model Inference Systems},
  author={Feiyang Wu and Zhuohang Bian and Guoyang Duan and Tianle Xu and Junchi Wu and Teng Ma and Yongqiang Yao and Ruihao Gong and Youwei Zhuo},
  year={2025},
  eprint={2503.08415},
  archivePrefix={arXiv}
}

@misc{li2026hbfsucks,
  title={HBF Sucks? A Full-Stack Characterization of High-Bandwidth Flash for KV-Centric LLM Serving},
  author={Zhuoran Li and Zhuohang Bian and Xin Huang and Yibo Zhao and Guangyu Sun and Youwei Zhuo},
  year={2026},
  eprint={2608.11668},
  archivePrefix={arXiv}
}
```
