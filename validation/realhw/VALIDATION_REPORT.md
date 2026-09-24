# 当前真机验证状态：P90修复后（2026-09-24）

本轮将thinking首token P90误差从+15.88%降到+0.28%；对另一轮完整真机复测为-0.43%。根因、修复、领域验证方法和替代框架比较见[综合报告](../SIMULATOR_REVIEW.md)。

当前统一使用vllm_runtime_v6，所有10组采用同一设置；step overhead=0、输出13.791142ms + 每并发136.881179us，保持原独立校准结果，未重新拟合真实TTFT。

| 场景 | TTFT均值 | TPOT均值 | E2E均值 | TTFT P90 | 吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: |
| azure_code_s600_n300_x4 | +5.25% | +2.89% | +2.77% | +6.84% | -0.17% |
| azure_conv_s600_n400_x1 | +2.35% | +1.62% | +0.79% | -0.36% | +0.38% |
| azure_conv_s600_n400_x2 | -2.97% | -5.36% | -5.18% | -1.89% | +0.33% |
| coder_s600_n300_x12 | -5.67% | -0.68% | -1.82% | -0.93% | +0.18% |
| sharegpt_n300_r10 | +0.14% | +0.66% | +0.10% | -1.15% | +0.31% |
| sharegpt_n300_r4 | +0.82% | -2.32% | -2.22% | -2.05% | +0.14% |
| thinking_s600_n150_x4 | -1.72% | -0.15% | -0.29% | +0.28% | -0.02% |
| traceA_s600_n400_x4 | -1.05% | -3.11% | -3.06% | -2.01% | +0.51% |
| traceA_s600_n400_x8 | -1.31% | +0.30% | +0.23% | +3.70% | -0.01% |
| traceB_s600_n800_x8 | -1.09% | -4.15% | -3.08% | +5.90% | +0.06% |

thinking均值TTFT-1.72%、P90+0.28%、P99+0.75%、max+0.63%；其中位数仍约-7.4%。其他组仍有约5%附近的均值和个别分位数残差，全部失败项见原始JSON。严格均值/论文口径/全部16项通过数分别6/10、7/10、2/10，traceB真实断流样本仍保留，不能称所有指标全部达标。

验证：277项完整模拟器测试通过，8/8 main已有字段一致；独立合成双峰648点，全部采集成功。原粗数据624点加新648点，共1272 ragged点；5个真实关键形状仅用作验证，未写回训练。细域缺测时显式回退粗测量，拒绝了会导致traceA×4大回归的早期候选。

环境边界：服务器连接已恢复，新监控已真机运行；19样本的短验证未见热限制、见功率限制；146样本采集中最高85°C，见热/功率限制。数据是在实际DVFS条件下取得，不能标成无降频基准；旧10组仍缺完整历史原因位。本轮没有更改驱动、频率和功率上限。

当前证据：[全10组](sim/diverse_ragged_20260924/summary.json)、[另一轮真机对照](sim/diverse_ragged_recheck_20260924/summary.json)、[新数据与校准来源](sim/calibration/vllm_runtime_v6_validation.json)、[277测试日志](../runs/wave_fix_20260924/unittest.log)。

在 `/home/kyb/HBFidea` 复现（严格全项仍会返回2）：

```bash
.venv/bin/python validation/realhw/evaluate.py \
  --real-root validation/realhw/runs/qwen3-8b --variant my_validation \
  --cluster data/clusters/1_a6000/vllm024_qwen3_8b_independent_calibrated.json \
  --jobs 4 --arrival-mode observed --threshold-percent 5 --require-pass -- \
  --admission_lag_steps 1 --cuda_graph_sizes vllm --decode_attention_grouping ragged \
  --operator_backend vllm_runtime_v6 --kv_allocation_mode scheduled \
  --output_delay_ms 13.791 --output_delay_per_running_us 136.881
```
