# 内部一致性 sanity checks（24 个已完成正式实验）

这批检查**不评估真机精度**，而是验证模拟器自身的**记账闭包**：请求时延、动态批、张量尺寸与 TP rank 记账必须互相闭合。
数据来源：私有 Release [results-repair24-2026-10-04](https://github.com/kangyubo-cm/tokensimHBF/releases/tag/results-repair24-2026-10-04)
的 24 个完整实验包（M1/M3/M4 × A1/A3 × thinking/traceA/traceB/coder；全部按计划跑满
10,812 / 43,058 / 172,800 / 43,011 请求，无截断）。

复现（只读，不写任何结果）：

```bash
python validation/sanity_checks/check_invariants.py --bundles /path/to/repair24/bundles   # 内含 m*-a*-*.tar.gz
```

## 1) Little 定律闭包：24/24 通过

- 平均并发 `L̄`：对每个 shard 的 `dynamic_batch_windows.jsonl` 取 `batch_time_integral`
  （即该 shard 的 ∫running_sum dt）求和后除以虚拟时长。
- 到达率 `λ` = 完成请求数 / 虚拟时长；`W` = 逐请求 `completion_s − arrival_s` 的均值。
- 结果：24 例的 **最大相对误差 0.123%**（中位 0.046%），且全部为负号——说明窗口积分与逐请求时间戳
  使用同一时间基准，残差只来自窗口边界的离散化。请求时延、动态批与调度记账互相闭合。

## 2) 张量尺寸与 TP 记账的几何比值

| 比值 | 几何常数 | 实测（精确配对上） |
| --- | --- | --- |
| M3/M1 KV 读流量 | 8064 / 10240 = **0.787500** | **0.787500**（A1/A3 × coder/traceB，共 4 对） |
| M3/M1 state（含 conv state） | 21.7088 / 32.19456 = **0.674300** | **0.674300 / 0.674301**（同上 4 对） |
| M4/M1 state（含 conv state） | 19.53792 / (2 × 32.19456) = **0.303435** | **0.303434 / 0.303435**（A1-coder、A3-thinking，共 2 对） |

其中 ×2 对应 M1 为 TP=2、递归 state 在 rank 上复制，而 M4 为 TP=1 —— rank 记账核对的直接证据。

**精确成立的条件（重要，避免过度解读）**：counters 记录的是**流式**流量，恒有

    流量比 = 步数比 × 每步字节比

（脚本第 [3] 节对全部 24 例逐例验证，相对误差 ≤ 2.2e-16）。当两次运行在同一窗口里流式扫过的
（请求 × 步）总量之比与其几何尺寸之比一致时——已确认 traceB/coder 的 M3/M1（A1/A3 共 4 对）以及
A1-coder 与 A3-thinking 的 M4/M1——总量比就精确等于几何常数；其余组合（thinking/traceA 的 M3、多数 M4）
的差数完全由上面的恒等式解释（例：M4/M1 thinking 总量比 0.038478 = 步数比 0.3177 × 每步比 0.1211，
而 0.303435 是几何常数）。
**因此不要把"四个 trace 全都等于几何常数"写成普遍结论**；正确表述是"几何常数是单位流式工作量上的不变量，
在流式剖面可比的配对上精确可观测"。两条关系都出自同一批 counters，不存在不一致。

## 3) 边界

- 以上是**模拟器内部一致性**证据（记账闭包），与真机精度是两件事；真机误差见
  [CURRENT_ACCEPTANCE.md](../realhw/CURRENT_ACCEPTANCE.md) 与 [docs/validation.md](../../tokensim-hbf/docs/validation.md)。
- 脚本只读 Release 包，不参与模拟，不改变任何结果。
