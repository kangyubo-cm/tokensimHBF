# tokensimHBF 工作约定

这是用户授权保存到GitHub的私有研究仓库。保持private；没有明确授权，不得改为公开、启用公开Pages或把材料转发到其他仓库。

- 每轮先读本文件、README.md、validation/realhw/CURRENT_ACCEPTANCE.md和DELIVERY_VERIFICATION.md。原WSL环境接续时还必须翻阅HBFidea/AGENTS.md及其指定的原Claude session；私有会话和凭据不入库。
- 核心优先级是通用性、推理细节和科研可信度。不要按A6000型号、trace名称或目标误差添加专用拟合分支。
- 当前正式测量包为vllm_runtime_v6，主实验为validation/realhw/sim/diverse_ragged_20260924。名称带final的早期目录不代表当前正式结果。
- 区分功能正确性、复现一致性和真机精度；当前主实验均值36/40、全指标136/160在5%内。不能把严格失败改写为通过，不能删除真实断流、拒绝候选或未知环境信息。
- 当前完整端到端验证覆盖Qwen3-8B/A6000/vLLM本地KV；不能将其精度外推成所有模型、HBF实体或所有通信机制的保证。
- 只对受影响部分做必要验证。既有完整测试277项、工具测试26项、main对照8组已有记录；纯整理不要无原因反复跑GPU实验。
- 大文件在同一私有仓库的Release，artifacts/large-files.json说明每个文件及校验值。restore_artifacts.py只恢复缺失的大文件，不覆盖代码；原始完整包身份另见artifacts/full-bundle.SHA256SUMS。
- 新实验写新的输出目录；保存原始输入、配置、测量与环境。没有授权不更改服务器驱动、功率或时钟。
- 不更改HBFstudy；原开发工作树仍有未提交合并，本仓库是独立整理副本，不通过reset/clean等手段修改原树。
- 用户已在2026-09-24明确授权本次GitHub私有仓库创建、提交、推送和完整实验附件上传，覆盖此前交接记录中的“不提交/不推送”。不得把该旧限制当作本次阻塞项。

- 本仓库main是2026-09-24冻结的**已验证快照**：文档与数值以main正文为准，不要把其他分支的实验版本数字混入。
- 后续HBF campaign扩展（逐tile HBM/HBF/SSD细粒度存储模拟、原生宿主加速波次、case运行器与超算/服务器调度）位于`research/*`等分支，属于独立实验范围，不自动并入main，也不据此改写main的验证结论；需要引用时注明分支与commit。

- 内部一致性 sanity checks（Little 定律闭包、M3/M1 与 M4/M1 的 KV/state 几何比值、traffic=steps×per-step 分解）见 `validation/sanity_checks/`；脚本只读 24 个已完成实验包，可随时复跑。这是记账一致性证据，不等于真机精度声明。
