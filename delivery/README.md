# tokensimHBF — 完整源码与实验交付

这是可以直接运行的本地研究快照：模拟器源码、模型/硬件/算子配置、测试代码、输入数据、真机原始记录、全部已保存的模拟版本和诊断记录都在包内。Python命名空间仍是TokenSim。不是只有发布网页，也不是指向原工作目录的软链接。

本次实际验收记录见[交付检查](validation/realhw/DELIVERY_VERIFICATION.md)，完整运行日志在verification/；新traceB复测800/800完整，但TPOT等仍有残差，详见该页。

## 先运行

Linux/WSL，Python 3.12。以下在本文件所在目录执行，模拟器本身不需要GPU和模型权重。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu.lock
.venv/bin/python lab.py verify-files
.venv/bin/python lab.py smoke
.venv/bin/python lab.py test
.venv/bin/python lab.py results --strict
```

最后一条会退出 **2**：历史主实验并非全部指标都在5%内。它直接读取真机与模拟的逐请求记录，复算160项，而不是复述网页数字。文件校验、功能测试通过与精度全项通过是三个独立判断。结果写到outputs/，不会覆盖保存的原始实验。若输出目录已经存在，给新实验指定新的--out。

```bash
# 全10组重新运行CPU模拟，使用冻结的v6参数，不重新拟合
.venv/bin/python lab.py reproduce --jobs 2 --out outputs/reproduction-01
# 默认保持上游main行为的8组对照
.venv/bin/python lab.py parity --out outputs/parity-01
# 自选模型、硬件、负载；传入路径相对tokensim-hbf目录
.venv/bin/python lab.py simulate -- --model data/psla/qwen3-32b.json --cluster data/clusters/8_h100/tp8.json --request_count 20 --prefill_mean_len 512 --decode_mean_len 32 --qps 1 --export_requests --results_path ../outputs/my-experiment
```

## 文件在哪里

| 路径 | 内容 |
| --- | --- |
| tokensim-hbf/TokenSim、benchmark.py | 完整模拟器运行代码 |
| tokensim-hbf/data | 模型、硬件、拓扑、连接器、所有现存算子包，包含v6与历史包 |
| tokensim-hbf/tests | 模拟器单元与回归测试 |
| tokensim-hbf/scripts/collect | 独立算子、ragged分布等测量与导入脚本 |
| validation/realhw | 请求计划生成、真机回放、环境监控、模拟回放、校准、逐请求比较、诊断脚本 |
| validation/realhw/plans | 全部已保存请求计划，主实验10组共3750请求 |
| validation/realhw/runs | 本地整理过的真机逐请求记录、日志、功耗、调度轨迹与复测 |
| validation/realhw/collected | 算子测量原始数据及测量健康记录 |
| validation/remote_snapshot_20260924 | 本次从服务器补齐的runs/collect原始目录；保留其原路径结构 |
| validation/realhw/sim/diverse_ragged_20260924 | **当前正式v6主实验**，10组；不是名称含final的早期目录 |
| validation/realhw/sim/diverse_ragged_recheck_20260924 | thinking独立真机复测对应的v6模拟 |
| validation/realhw/sim的其他目录 | 早期、失败候选、消融、敏感性、校准和诊断，全部保留 |
| validation/golden、validation/runs | 上游基线、main一致性、HBF语义、模型硬件能力矩阵和历史测试日志 |
| datasets、tokensim-hbf/qwen-bailian-usagetraces-anon | ShareGPT、Azure、Qwen源trace和已使用tokenizer |
| tools/aiconfigurator、tokensim-main | 已用测量工具源码和上游main源码参考，不要求在线拉取 |
| acceptance | 从原始数据重算的主实验结果、24个数值未通过项及完整性结论 |
| EXPERIMENTS.csv / .json | 实验目录索引，明确当前/历史/拒绝候选，不能将历史失败混算成当前状态 |
| SHA256SUMS、PROVENANCE.json、ENVIRONMENT.json | 全文件身份、工作树来源和依赖快照 |

完整实验方法、逐项误差原因及修复状态见[当前验收说明](validation/realhw/CURRENT_ACCEPTANCE.md)。产品说明、原版代码评议和模拟器选型见[tokensimHBF介绍](tokensim-hbf/README.md)与[发布页](tokensim-hbf/docs/release/index.html)。

## 现在究竟通过多少

- 主实验：3750计划请求、3749成功匹配，旧traceB有1次真实断流。
- 四种均值指标共40项，**36项在5%内**。TTFT/TPOT/E2E/吞吐的场景等权平均绝对相对误差约2.24%/2.12%/1.95%/0.21%；这些不是逐请求MAPE。
- 把P50/P90/P99/max也算上，共160项，**136项在5%内，24项为5.18%–9.89%**；要求一组16项及样本完整性全部通过，则2/10组通过。
- thinking P90的原+15.88%已通过通用算子建模修正降到+0.28%，对另一轮真机为−0.43%。不是还留着那项15%的错误。
- 剩余项没有全被唯一归因，也没有伪装成已修复。保留它们不等于功能测试失败；也不能因此承诺所有场景均≤5%。

历史真机缺少连续限频原因，部分结束温度86–87°C，不能排除稳定的环境偏差。新的监控和断流判定已经补上。CPU复现只验证可重现性，不是新的真机校准。HBF实体硬件、所有混合架构模型、多GPU通信都不因这个Qwen3-8B/A6000本地KV实验而自动获得实测精度保证。

## 真机实验与交付范围

见[真机运行说明](SERVER.md)。GPU实验必须显式执行，lab.py不会自动占用GPU。模型权重、CUDA/驱动和GPU环境不放入此包；新机器需另备Qwen3-8B权重和相应vLLM环境，真实KV容量以该次服务日志为准。

包内保留全部本地已保存实验和已取回的服务器实验；未记录或被历史任务覆盖的状态不能凭空恢复。历史清单里的旧绝对路径保留为证据，新入口从当前目录定位文件。排除.git、虚拟环境、缓存、凭据、Claude私有会话和内部交接文件；不删除工作区中的任何原件。第三方原许可随文件保留，本快照不宣告新的开源许可，也没有进行公开发布。
