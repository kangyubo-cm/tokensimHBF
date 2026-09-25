# 当前任务与后续范围

本页是当前检查点；历史过程保存在Git、MANAGER_STATE.json及reviews/approvals/manifests。最新用户纠正优先。两任务均gpt-6-sol/max，不新开任务。

## 正式运行

- 首轮B200八卡、节点总4QPS、prefix-off128逻辑格全部曾登记。50并发接管后实际复核：50运行、78排队；M1–M6全部48个A2/A3已启动，另有M1/M2的A0 traceA。尚无完整正式结果验收。
- M7旧16已全部按未启动历史退休并清除hold，共性INT4跨内部bin解包漏计已修；新16 exact540f670已登记并经经理现场复核，manifest e9af88513f2f8f756c37f6e268c94f906cdcf3a4c0d11dba7f26bb661e9b6e66，approval m7_prefix_off_540f670_bin_fix.json。40原worker身份/attempt/输出保持，未信号或重启；新16正常pending，当前hold0。
- 原始M7 traceA row24577完整556输入/11输出/11步已双重检查；首prefill两内部bin、60 MoE层每bin正成本、8rank有限2MiB片段，实际near峰41,941,192B<40MiB。不是完整trace结果或新硬件精度证明。
- 其他112科学版本保持；M3旧7e、M6旧792是未启动退休历史，不重新调度。8个历史M4失败和所有非正式pilot不计入当前128完成数。
- 唯一dispatcher PID421874/24ff232，当前50单线程worker，原40身份与所有attempt/output/lease保持。所有服务器文件/home/kyb/HBFidea；RAM预算192GB、hostfree48GB、home20GiB底线。无驱动/他人任务/HBFstudy修改。

## 并行分工

- session1：CPU共享模板模块9526102已经理接受并集成918f5f9；3项独立检查通过，整数/文本一致，浮点差<=1e-12s。仅供未来版本；不热改/重启当前case。QPS工具最小修复后封存，立即完成H100 off/on所有32模型架构组合的核心/ledger自查，然后做保持数值的MoE CPU热点优化。
- session2：M7 exact16替换及实际off128选择已通过经理复核；继续完成prefix-on128准确版本/配置绑定和H100 off/on共256格后续配置，负责唯一队列及完整结果自查。M7 off保留afafe核心，新prefix/H100可使用已接受CPU优化，避免反复重绑M7。
- manager：集中审阅完整模块、配置批次和新完整结果，复用未变证据；不增设无关审批。真实off128 selection已更新为PREFIX_OFF_SELECTION_REVIEW_M7_540.json，集中签发最终on配对review/approval；控制器phase-order升级草稿已过时，须绑定新registry/holds且保留worker。
- 本机总4核心：session1 CPU0/2，session2 CPU4/6；manager复用同池。OMP/BLAS单线程。服务器在算时继续后续开发，不空等。

## 已具备、不要重做的证据

- 八模型及四架构实现已通过分批模型/精度/容量/时序复核；A0/A1各32原配置批准并登记。
- Prefix完整recurrent/conv/window/compressor/history/Engram状态快照、容量/物理页/恢复/lifetime修正已实现。15核心测试、独立history生命周期反例通过；原M6A2真实请求对off/on都136输入/10输出，on有效prefill88、复用48token，8rank恢复和write-padding守恒。不再重跑该pair。
- Prefix执行schema、流式producer/checker/aggregate/comparator、off优先队列阶段、准确外部配对证据接口已通过集中复核；A0 snapshot_read为null/not_modeled，不能改成伪零。B200 on128已最终签发科学批准979/b01并全部登记，50个原worker保持；旧fe2候选是历史草稿。
- H100四架构×八模型32套核心配置和W4A16执行路径已实现/复核；原生HBM80GiB、H3研究HBM192GiB、共同fabric不变。尚未正式运行H100。
- 旧weight-wave归类变量遮蔽已在41d修复，旧受影响版本dirtywriteback后按tensor_class拆分read/busy/queue不用于跨版本比较；原始数据不覆写，总量和独立logical计数保留。旧低精度energy差异也作指标资格限制，不重跑所有case。

## 必须完成

- [ ] B200 prefix-off128完整运行并session自查+manager复核；先48新模型HBF、再48传统存储、32空白模型。
- [x] M7替换收据/真实off128选择更新；其他112不动。
- [ ] B200 prefix-on完整状态配对128，绑定实际off版本并声明整体prefix策略变化，不当作纯命中率单因素。
- [ ] H100 prefix-off128与prefix-on128，固定同一4QPS与共同通信。
- [x] 最新用户已取消本轮QPS扫描与额外缓冲扫描；历史工具/方案封存。
- [ ] 所有完整case双重结果复核、异常分析和科研报告，不能把模型通过小fixture视为新硬件已5%校准。

本轮最终范围512格，固定4QPS；完成并分析交付后收尾。tokensimhbf-40每小时监看保持ACTIVE，旧tokensimhbf暂停；全部承诺范围完成或用户明确停止后才能结束监看。

当前配对身份以新inventory SHA5d0d2061...为准；旧9dc清单和旧selection仅历史。M7新off540→当前core四架构cold8/warm1桥4/4通过，复用而不重跑。现场RSS约117.0GB、MemAvailable127.1GB、home101.3GB，40个progress均更新；无完整正式结果。

## 最新用户决定：固定4 QPS、512格、最多50并发（覆盖旧范围）

本轮最终范围为8模型×4存储×4trace×B200/H100×prefix-off/on×1个节点总4QPS=512格。完成、双重结果检查与分析交付后收尾；不再将QPS十档、96粗筛或缓冲敏感性列作本轮必做。B200 off/on各128、H100 off/on各128。QPS_STRATEGY.md仅保留历史参考，不能自动据其扩展队列。
用户授权最多50单线程worker，52逻辑线程留2；仍保留RAM192GB、hostfree48GB、home20GiB底线和唯一dispatcher。新worker初始4GB预算；运行成熟后按真实RSS高水位+25%余量计占位，需准确实现/操作审核，不把永久4GB floor误当实际内存。原worker不重启。本机仍4核，两个sol/max任务不增员。

B200 on128最终批准：approvals/b200_prefix_on_128_979784e.json，science979784e，manifest b01e64246fc19914921d2b5c0d03ad32ba27de4ef148d129d63fc7e6b7d85fb1，formal-ready128。准确profile/code桥均在approvals；不得在旧f128 controller上登记on。配置完成256/512（B200两prefix），H100256继续补齐。

50worker操作已完成并独立核查：reviews/CONTROLLER50_HANDOFF_LIVE_REVIEW.json；不是只配置上限。M6的8格已实际启动。H100 M7 A0 traceA在off/on两格各有4条请求超过单请求容量上界，按capacity-infeasible结果明确记录，不删请求或改QPS；其余H100配置继续。

B200 off/on256格已实际登记并经理现场复核：registry44644a65...，13批，50个off运行、78个off与128个on待运行，完整结果验收0。后续主要配置工作只剩H100 off/on256；不再反复检查已冻结B200输入。

H100核心与32组合off/on共64账本已接受：reviews/H100_CORE_PAIR_INTEGRATED_REVIEW.json，5测试通过。A0 stateful快照8GiB（B20016GiB）是明确研究预算差异；M4/M5/M6的标量token容量上限字段已置null避免把虚拟allocator槽当物理最大上下文。session2继续256格准确配置和capacity_limited接口；session1转M5/M6实测CPU热点优化，冻结case保持。

最新用户要求优先512全部入队自动产出，节省模型调用。H100off51物理128格和93资产已核对通过，可复用；剩余为capacity_limited汇总/配对的双重审阅gate与真实runner契约、H100on完整绑定。可选e6fe978 CPU优化不插入本轮，session1提交STATUS后等待具体核心问题；配置后降低轮询频率，不持续询问。

H100off128最终5708已科学批准：manifest552eea15...，approvals/h100_prefix_off_128_5708ce0.json。真实非科学容量链条已验证64初始化capability事件/0推理/43058全unreached，汇总必须经session+manager才reviewed_capacity_limited；13针对性检查与13旧batch兼容验证通过。唯一50→50 controller升级5708已另签操作批准，session2可完成接管及off登记后直接交真实inventory。最后on128代码与资产齐备，只待实际off身份/两份review/最终approval，不再相邻升级controller。
