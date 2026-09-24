# 真机实验入口

模拟器CPU运行和重算历史结果不需要服务器。重新测量需要独占或明确隔离的GPU、模型权重，以及与实验配置对应的vLLM环境。保存日志、实际到达时间和真实KV块数，不能将显卡型号相同当作服务容量相同。

```bash
export TOKENSIMHBF_REAL_PYTHON=/path/to/vllm-env/bin/python
export TOKENSIMHBF_NVIDIA_SMI=nvidia-smi
bash validation/realhw/run_real.sh /path/to/Qwen3-8B qwen3-8b \
  validation/realhw/plans/traceB_s600_n800_x8.jsonl outputs/real-traceB-01
```

必须使用新的输出目录。脚本启动自己的一份服务，预热后回放，记录真实请求、运行日志、版本、KV容量、连续温度/频率/限频原因、功率和环境；退出时只清理自己启动的进程。断流、请求丢失、输出token不足、重复ID或非法时延都会使实验返回非零。已有失败结果不会被批量入口当作成功跳过。run_all_real.sh可以顺序执行显式传入的多个plan。

当前基准使用vLLM 0.24.0、torch 2.11.0+cu130、BF16、block16、8192 token/batch、256 seq、32768 context、prefix caching和0.90 GPU memory utilization。服务输出与仿真参数应同步；block总数应读runtime_capacity.json，不能在别的机器沿用12086。

本项目原服务器仅进程范围的NVML兼容设置如下；普通机器不需要：

```bash
export TOKENSIMHBF_REAL_PYTHON=/mnt/n0n1/kyb/envs/vllm024/bin/python
export TOKENSIMHBF_NVIDIA_SMI=/mnt/n0n1/kyb/nvidia580173/lib/nvidia-smi
export TOKENSIMHBF_NVML_LIB=/mnt/n0n1/kyb/nvidia580173/lib
export HF_HOME=/mnt/n0n1/kyb/cache/hf
```

这些路径是部署示例，不是模拟器算法参数。脚本不更改系统驱动、功率上限或锁定频率。旧pipeline.sh是原服务器的整批回放加AIConfigurator采集配方，包含原服务器目录；跨机器使用上面的通用入口。原始采集器分别位于tokensim-hbf/scripts/collect和tools/aiconfigurator/collector，任务配置在validation/realhw/manifests。

主结果冻结在v6，不自动重拟合。新真机回放后使用run_sim.py的--real-arrivals，选择该次实测容量和相同runtime参数，再用compare_real_sim.py比较。失效请求要先报告完整性；不能删掉后称为整组通过。完整例子和参数见tokensim-hbf/docs/release/user-guide.md。
