# tokensimHBF

2026-09-27 当前实验入口：[原批准模型 A1/A2/A3 自动实验（有效60项）](research/campaigns/hbf_p1_static_v1/README.md)：M2已取消，新增SSD20排队，服务器48单线程并发，并由本机最多4核承接原HBF待跑8项。此前[第二阶段 hbf_micro 交付](research/hbf_micro_v2/README.md)及其K3/Qwen候选矩阵保留为历史，未作为本轮正式实验；第一阶段见[hbf_micro基础](hbf_micro/README.md)。下文2026-09-24发布验收及其哈希属于冻结发布快照。

当前 M1/M3 CPU 原生优化的实现、等价验证与版本切换见[优化报告](research/campaigns/hbf_p1_static_v1/diagnostics/cpu_optimization_v1/REPORT.md)。旧部分结果与新版本严格分开保存。

**私有研究仓库 · 完整模拟器、实验代码与结果 · 2026-09-24研究快照**

tokensimHBF基于[TokenSim](https://github.com/pku-lemonade/TokenSim)，面向LLM推理、KV管理和HBF/多级内存的体系结构研究。保留TokenSim命名空间和tokensim-hbf目录，增加模型结构与状态表达、可配置内存层次、推理成本来源和真机验证工具。

## 完整内容从这里取得

- **[完整源码与全部实验包（约656 MB）](https://github.com/kangyubo-cm/tokensimHBF/releases/tag/v2026.09.24-research)**：原始数据、所有保存过的实验版本和运行记录一并提供；解压约2.12 GB。
- 本仓库直接保存完整模拟器实现、配置、测试脚本、说明和关键结果。6495个算子数据库、参考工具及原始实验文件位于同一私有Release附件；文件路径、大小和校验值见[清单](artifacts/large-files.json)。全部内容仍在GitHub，读取需要本仓库权限。算子数据库也在附件中，首次运行前先恢复配套文件。
- GitHub默认的Source code ZIP仅含Git文件；要获得完整实验，下载上面的full.tar.gz，或执行恢复脚本。恢复只补大型文件，不覆盖源码和说明。

## 运行

Linux/WSL，Python 3.12。普通模拟不需要GPU或模型权重。

```bash
gh repo clone kangyubo-cm/tokensimHBF
cd tokensimHBF
python3.12 restore_artifacts.py
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu.lock
.venv/bin/python lab.py verify-files
.venv/bin/python lab.py smoke
.venv/bin/python lab.py test
.venv/bin/python lab.py results --strict
```

results --strict对冻结主实验应返回 **2**，因为仍有指标超过5%；这不是软件执行失败。新实验写outputs/，已保存的交付测试在verification/。

```bash
# 登录有权限的GitHub账户后，取回并校验6495个配套实验文件
.venv/bin/python restore_artifacts.py
# 已有完整包时，无需再次下载
.venv/bin/python restore_artifacts.py --archive /path/to/tokensimHBF-2026.09.24-full.tar.gz
# 十组端到端CPU模拟，使用固定v6参数，不重新拟合
.venv/bin/python lab.py reproduce --jobs 2 --out outputs/reproduction-01
# 八组上游基线对照（需先恢复源trace）
.venv/bin/python lab.py parity --out outputs/parity-01
# 自选模型、硬件和负载
.venv/bin/python lab.py simulate -- --model data/psla/qwen3-32b.json --cluster data/clusters/8_h100/tp8.json --request_count 20 --prefill_mean_len 512 --decode_mean_len 32 --qps 1 --export_requests --results_path ../outputs/my-experiment
```

恢复脚本调用你已认证的GitHub CLI，WSL中也可使用Windows GitHub CLI账户；不在代码中保存token。新真机测量需要另备模型权重与GPU环境，见[SERVER.md](SERVER.md)。

## 源码、测试和数据位置

| 内容 | 入口 |
| --- | --- |
| 模拟器实现与命令行 | [TokenSim](tokensim-hbf/TokenSim)、[benchmark.py](tokensim-hbf/benchmark.py) |
| 模型、设备、拓扑、HBF与算子表 | [data](tokensim-hbf/data) |
| 模拟器测试 | [tests](tokensim-hbf/tests) |
| 实测、回放、校准和比较脚本 | [validation/realhw](validation/realhw)、[collectors](tokensim-hbf/scripts/collect) |
| 请求计划与原始真机结果 | [plans](validation/realhw/plans)、[runs](validation/realhw/runs) |
| 当前正式v6主结果 | [diverse_ragged_20260924](validation/realhw/sim/diverse_ragged_20260924) |
| 算子原始测量 | [collected](validation/realhw/collected) |
| 所有实验、历史候选与诊断索引 | [EXPERIMENTS.csv](EXPERIMENTS.csv) / [JSON](EXPERIMENTS.json) |
| 配套算子数据库、原始数据与参考工具 | [恢复清单](artifacts/large-files.json)，完整包内保留原目录 |
| 上游基线与参考采集工具 | [tokensim-main](tokensim-main)、[AIConfigurator](tools/aiconfigurator) |
| 已执行的交付验证 | [verification](verification)、[DELIVERY_CHECKS.json](DELIVERY_CHECKS.json) |
| 当前Git文件与完整包身份 | [SHA256SUMS](SHA256SUMS)、[完整包逐文件清单](artifacts/full-bundle.SHA256SUMS) |

## 说明与使用建议

- [项目介绍与相对原版的能力](tokensim-hbf/README.md)
- [使用指南：换模型/硬件、配置HBF、解释结果](tokensim-hbf/docs/release/user-guide.md)
- [对原TokenSim的代码评议与修正](tokensim-hbf/docs/release/design-review.md)
- [真机验证方法和完整误差表](tokensim-hbf/docs/release/validation.md)
- [当前每个残差的原因与处理状态](validation/realhw/CURRENT_ACCEPTANCE.md)
- [本次交付检查与新traceB复测](validation/realhw/DELIVERY_VERIFICATION.md)
- [TokenSim、tokensimHBF、LLMServingSim等的选型](tokensim-hbf/docs/release/choosing-a-simulator.md)
- [完整包目录与运行说明](BUNDLE_README.md)

## 当前证据与边界

277项模拟器测试、26项实验工具测试、8组main对照、4个运行示例均通过。独立目录重新执行十组模拟，160项汇总数值与冻结结果一致。

主实验覆盖Qwen3-8B BF16 / A6000 / vLLM 0.24本地KV路径，3750计划请求中3749成功匹配。均值指标36/40、全部汇总指标136/160在5%内；余下24项为5.18%–9.89%。TTFT/TPOT/E2E均值指标的场景等权平均绝对相对误差约2.24%/2.12%/1.95%，吞吐约0.21%，**不是逐请求误差上界**。

thinking P90原+15.88%经通用注意力模型修正降到+0.28%，另一轮为−0.43%。旧traceB的一次真实断流保留；本次复测800/800成功，但TPOT mean仍−6.66%，并实际记录到热/功率限制。新旧结果分别保存，不择优混合，也不把环境因素视为全部误差的唯一解释。

HBF实体硬件、其他模型与多GPU通信不能自动继承这批精度。各阶段失败候选仍作为历史证据存在；目录名称带final不代表正式v6版本。

## 来源与私有属性

上游main固定a94554a0bc10053da4d6306008fee3d982280f1c，hbf固定0b8d75184f404ab95b69dc0e003ad5623946db0d。当前仓库是独立整理的工作树快照，不改动原开发树的未提交合并；完整来源见PROVENANCE.json。

本仓库保持private，不启用公开Pages，不新增开放源代码许可。第三方文件原有许可和归属原样保留。凭据、私钥、原Claude会话、运行环境缓存和模型权重不入库。
