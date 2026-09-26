# 第二阶段：快速HBF服务模型与新Hybrid模型

当前交付为独立微结构参考＋tokensimHBF快速系统后端。正式32格仅生成候选，未授权执行；旧128/512实验不恢复。详细模拟只用于有界微实验/窗口，不进入完整生产trace的逐page主循环。

[本轮完整结果与放行结论](REPORT.md)：完整traceA约215秒、峰值1.72GiB；自动建议32workers；混合队列失败区域仍保留，正式32未放行。

## 入口

- [HBFSim参考评估](docs/HBFSim参考评估.md)
- [实现、假设与使用](docs/IMPLEMENTATION.md)
- [当前最终留出验证](tables/heldout_final.json)
- [32格候选manifest](manifest32.json)
- [Kimi/Qwen源配置与存储账本](model_ledger.json)
- [16组semantic primitive示例](primitives/index.json)
- [详细/快速模型源码](../../hbf_micro/README.md)

正式放行需结合完整报告里的失败区域与模型假设。微模型留出误差、模拟器CPU运行时间、预测系统的虚拟时间、真实硬件精度是四种不同量。任何一项通过，都不自动证明其他三项。
