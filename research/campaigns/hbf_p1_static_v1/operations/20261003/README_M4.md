# M4 修复后的正式完整实验：唯一数据入口

本批只包含修复后的 M4（NVlabs GDN2-1.3B）八项正式实验：A1（GPU-HBM-SSD）与 A3（H3：GPU-HBM-HBF），各回放 traceA、traceB、coder、thinking 的完整官方请求和原始输出长度。B200 八GPU，TP1 × DP8，节点合计4 QPS，prefix-off。模型权重为BF16，递归state为FP32。

唯一科学代码版本：`241ae4eca611e134783b690b92475e6ea9042281`。本批不得与旧的错误权重placement结果、historical completed24、旧A2结果、短discovery窗口混合。每项完整结果独立成档，包含 case/status/summary、request结果、operator、memory-link、counter、dynamic-batch窗口、capabilities和所有DP分片。

| trace | 每个架构的请求数 | 输入tokens | 输出tokens |
| --- | ---: | ---: | ---: |
| traceA | 43,058 | 100,382,715 | 18,535,289 |
| traceB | 172,800 | 158,029,113 | 15,833,228 |
| coder | 43,011 | 247,212,429 | 34,763,950 |
| thinking | 10,812 | 51,496,311 | 39,472,157 |

八项均完整成功。`M4_FORMAL_INDEX.json`保存逐项绑定配置、完整summary与归档SHA256；`SHA256SUMS`供下载后校验。`tokensimHBF-source-inputs-241ae4.tar.gz`包含该提交的完整源码、实际执行的四条完整q4计划和模型/设备/cluster/fabric绑定文件、执行程序。

M4为纯递归注意力结构，传统global KV不适用；state访存已记录。外存物理读写为0，是权重和请求state驻留HBM的本批结果，不能解释为漏记。H3器件参数含研究假设；本批是模拟器结果，没有宣称M4已经完成真机时延校准。GC时延、真实GC WAF和寿命仍不作为结论。

## 使用

1. 下载本发行页的八个逐case归档、公共源码/输入归档、索引和SHA256清单。
2. 按SHA256校验后解压；保留A1、A3和trace目录标识。
3. 查看case内的`case.json`、`summary.json`和各`.jsonl`。合并流与分片流同时保留，统计时不能重复累加两份。
4. 重跑时使用科学提交241ae4，在原有生产环境或按依赖安装环境；case中的绝对路径应改到解压后的对应位置，科学参数、输入计划内容和哈希保持原样。不要直接用旧main的运行代码重放本数据。完整输入已随公共包提供，无需用短窗口代替。

发布页只以本索引的八项为当前M4正式结果；历史分支保留用于追溯。
