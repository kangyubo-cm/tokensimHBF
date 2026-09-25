# 当前任务与不可遗忘后续

本页只保留当前状态，历史过程保存在 Git 历史、MANAGER_STATE.json 的批次记录及 reviews/approvals/manifests。最新用户纠正优先。

## 当前运行与审批

- 唯一服务器 dispatcher：PID10242，代码 f128157；上限40单线程worker。A0登记后确认40 running、88 pending，所有40个progress更新，无新正式完整结果。M1–M5各8个运行；修正版M6及M7/M8各8个排队。
- 64个HBF、32个A0、32个A1共128个逻辑case已经登记；仍未有完整正式case被验收，登记不等于实验完成。
- M6旧792e72a八个runkey均未运行，已被60e6482修正版替代并标superseded_unstarted。M3旧7e版本同样仅为未运行历史。不能重复计数或重新启动。
- A0批准：代码6fb23f3，manifest c54b5f74f7b4a0182e8cfe8678b932e08be73469ae13fa37dad3592f2c18b64d，approvals/a0_prefix_off_6fb23f3.json。M1–M6共24个P2，M7/M8共8个P3。远端前置验证通过后无需再次等批准。
- 服务器所有任务文件在/home/kyb/HBFidea；旧/mnt记录仅历史。内存预算192GB、hostfree48GB、home磁盘底线20GiB；不改驱动、不动他人任务/HBFstudy。

## 当前分工

- session1（gpt-6-sol，max）：prefix核心已通过经理复核并集成21791a8。继续H100四架构硬件/执行精度模块，沿用同模型TPDP/fabric，不启动正式实验。A0/A1原生80GiB；A3仍研究192GiB；H100 HBM阵列和A2/A3入口采用3.35TB/s研究预算。不能套用B200原生FP4峰值。
- session2（gpt-6-sol，max）：128个prefix-off已登记；继续prefix-on完整模块、各模型状态账本及准确配对配置，使用经理批准的真实off128版本清单；选一个M6 A2原始完整请求对功能pilot，正式on仍需准确审批。继续唯一队列和完整结果自查。
- manager：只对完整新模块、真实缺陷与新完整结果集中复核；已通过且未变证据复用。保持Git/current入口准确，逐个完整case双重结果审核。
- 本机只用4核心：session1 CPU0,2，session2 CPU4,6；manager复用此池，各进程OMP/BLAS单线程。服务器计算时继续开发，不另开工作会话。

## 已具备的能力与验证

- M1–M8模型/精度与A2/A3核心、原始请求功能证据均已审阅；HBF64case有准确科学审批与冻结配置。
- A0 HBM核心修复抢占/重算状态、方向记账和最终导出；两组原完整数值事件保持失败导出原状态，以最终微型export结合验证，无全量重跑。32配置集中核对38个Git资产及控制变量通过。
- A1 SSD保留180GiB HBM、4个PCIe5 SSD，无额外DRAM；NVMe命令粒度/mixed队列/散读/物理staging修正，27项集中检查通过。A1正式32case已签发exact411dd43批准，待远端文件验证后登记。
- prefix配对pending接口17c2fd7已集成，2项测试通过；模板不具备正式运行资格，不能把参考off manifest当全部实际off版本。

## 必须完成的剩余范围

- [ ] B200 prefix-off128：P1新模型HBF48、P2传统存储48、P3空白模型32，全部完整运行并双重结果复核。
- [ ] A0批准批次登记及完整运行；A1配置/pilot/32case科学审批与运行。
- [ ] 完整prefix状态快照、容量、物理位置、写入/恢复时序与代价实现；不可仅普通KV命中跳过递推状态恢复。
- [ ] B200 prefix-on配对128case，独立保存结果并明确非prefix实现变化，不能遗忘。
- [ ] H100采用相同通信控制的单档平台比较。
- [ ] 后续QPS0.05、0.1、0.5、1、2、4、8、16、32、64及必要的缓冲/命中率敏感性，分批推进。
- [ ] 每个完整case由session2自查后manager复核，解释异常、保留失败；无完整正式结果时不能宣称验证完成。

已启动worker/attempt/输出/科学版本保持；CPU优化只作用于尚未启动或后续新版本，不热改、不重启旧case。控制器调整如确需执行，须保留全部worker并绑定准确操作批准。只通过tokensimhbf-40每小时监看，旧tokensimhbf已暂停；只有全部承诺范围完成或用户明确停止才能结束监看。

## 后续版本CPU优化

经理提交1913a16精简MemoryFabric idle-template，只复制/回放参与当前传输的存储栈，并缓存平面索引。三个局部cold8/warm1探针的延迟、资源事件和所有rank快照逐字节一致，24相关检查通过；单次本机前后样本耗时降低约16–24%，不外推完整trace速度。冻结实验不改，不为此重启case；A1关闭该模板路径。

A1配置/账本生成器fa2a0dc已经理集成d841d6d并通过7项合同检查；原traceA row46完整68输入/10输出/10步的8rank SSD/PCIe/HBM事件与32个HBM partition峰值独立核对通过。只待不影响数值的SSD capability标签更正和32case最终绑定，不重跑该数值pilot。

Prefix f56f653已修正物理owner；经理发现并复现活跃请求的压缩history引用在snapshot LRU驱逐后丢失后备来源，需补生命周期与piece offset物理页计量。A0/HBF/SSD均按真实引用或显式复制处理，不能免费恢复已释放的history。

首轮prefix-off128个科学case已全部逐项复核并批准。当前96已登记，最后A1 32审批为a1-prefix-off-411dd43-20260925-01、manifest29d431ff...；session2完成远端前置文件验证后可直接原子登记，不需再等批准。批准/登记都不等于完整运行或结果验收。

## 当前完成检查点

首轮128个prefix-off正式case已全部登记，最后一次独立live检查40运行/88排队，原40worker身份保持，无新完整case验收。prefix核心f56+b355集成21791a8通过15项测试及经理独立history生命周期/page-padding反例，3个off科学探针共同字段逐字节一致。旧缺陷已修复，不再作为当前blocker；新的prefix配对执行schema/配置/pilot仍在进行。真实off选择reviews/PREFIX_OFF_SELECTION_REVIEW.json已批准128项，排除16旧版本。

原始prefix请求对功能证据已经理复核：core217，原traceA rows42952/42989完整保留，off/on均136输入/10输出/10step，on有效prefill136→88、复用48token，8rank状态恢复，snapshot媒体write=payload+padding且页对齐。此证据不外推全trace性能；无需重跑。正式on128仍等完整执行配置模块与精确审批，比较前需逐off版本检查非prefix数值差异。

## 2026-09-25版本配对检查与H100集中审阅
32个模型/架构old→new同profile冷prefill8+热decode1探针，延迟及snapshot数值全匹配；发现并修复_fetch_weight_wave日志变量遮蔽，commit41d8742。新9项内存路径检查通过，M4A2资源分类已恢复与旧a466一致。旧受影响版本dirtywriteback后按tensor_class拆分read/service/queue不可用于对比，原始数据保留，总量与独立logical计数仍可用；A0和a466M4不受该归类缺陷影响。旧低精度GPU能耗的scale-byte估算差异另作指标资格限制。不要重跑正式case。
H100155模块集中待修：重复token bins的W4A16专家解包不能免费复用；indexer_unpack报告分类避免双重加和（E2E phase只计一次）；首轮H100 A1采用B200 A1同样0额外catalog reserve政策并扣staging/workspace。未来可选reserve敏感性另列，不更改B200冻结结果。

Prefix正式模块df9集中检查待统一修复：on-schema aggregate/comparator真实入口；16token缓存边界与容量执行tile分开描述；A0 snapshot_read不能独立归因时null+status，padding0，producer/checker/observability/aggregate一致。用微型A0真实导出衔接验证，原M6A2pair不重跑。当前df9不批准正式on。

H100155+7eb已在经理集成1e27b37：M5/M6按bin重复解包、indexer子块复用/非加和归类和A1预算政策已落实。M7的INT4路径仍按整步union解包再按tokenfraction摊，需要补同类跨bin计费和MoE workspace账本；session1交影响范围，不修改任何已冻结case或队列。H100尚未正式放行。

## 最新M7共性修正与完整执行模块
M7所有16个旧off runkey已核实pending/attempt0/PID/output-null并hot-hold（sha d9e9d7f...），没有DB退休/worker信号；其余112继续。经理通用反例确认跨bin解包漏计，现核心afafe30包含cfc通用2MiB默认和真实bin计费；4个新M7检查通过。M7 A2 tile664→553，A0加2MiBworkspace，A1/A3细小容量变化；由session2仅重绑M7四架构16格，并选一个input>553/短output原请求新功能pilot后经理签发。旧65步pilot不重跑，未签新approval不替换/退休旧key。
完整prefix执行/结果/aggregate/phase-order/b72证据读取已集成，21campaign+2新增检查通过；既有A0tiny实际producer接口复核通过。先刷新M7 off基线，再一次更新off128选择与on128提案，旧fe2提案保持历史。控制器交接草稿旧空hold条件已过时，当前不执行。
