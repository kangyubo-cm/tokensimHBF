## 2026-09-27 最新：M1/M3原生CPU优化已落地

76ad286实现静态布局/C批处理/连续数组/精确路由，18对核心步＋6对完整请求短回放科学一致。22项低进度case以新ID/精确binary绑定替代旧尝试，旧输出保留；M1/M3的A2-thinking两项保留原进程避免重跑损失。总有效60不变；21新native已启动、1按内存预留等待，其他26server与local4保持。controller20c2163自动成熟RSS计量及有效版本统计，限额不变。详见cpu_optimization_v1报告；下方旧状态是历史。

---

## 2026-09-27 最新：M1/M3优先CPU池，48进程保留

用户指定全部M1/M3首要，M5/M6可慢跑。controller e5a2a17已把M1/M3的24项分配20物理核心池，其他24项共享6物理核心；优先任务结束后自动归还空闲核心。原PID/科学版本/输入输出保持，本机4核分工不变。短诊断确认SMT干扰及大量Python访存/资源记账调用，见diagnostics/cpu_priority_20260927报告。新服务器规格未确认、未接入。

---

## 2026-09-27 最新：server48，新增M5 SSD四项

用户明确server再加4线程运行M5 SSD四trace，target_workers=48。原44 PID/输出保持，本机4核和原HBF8任务分工不变。SSD M6四项继续等待，有效范围60。成熟worker依据VmHWM+25%更新占位，RAM192GiB/hostfree48GiB/disk20GiB不变。

---

## 2026-09-27 最新：server44＋本机4核，仅原HBF待跑8交本机

原32仍运行。已增加M1/M3/M4的SSD12，服务器现44；用户明确本机只承接原HBF M5/M6×A2/A3×coder/thinking8。新增SSD中M5/M6的8仍在server排队。全局60范围不变，execution_hosts防重复派发。local_hbf8_v1本机队列现4个M5运行、4个M6按RAM等待；affinity0,2,4,6，预算16GiB，M6按12GiB初始占位。结果自动上传server独立复核，无GPT轮询。controllercf3552d，科学worker99a65e23/SSD4db0102不变。

---

## 2026-09-27 最新：追加A1 SSD20项，有效60

用户授权M1/M3/M4/M5/M6×GPU-HBM-PCIe SSD×四完整trace，共20个对照。原40优先，新增20排队等待空位；总并发32。原worker99a65e23继续，新增SSD与控制器4db0102，模拟核心一致，只有A1运行入口/记录和追加队列改动。原manifest48冻结，queue_override引用独立SSD20 manifest；M2仍排除。配置20项核对、8项SSD测试、5项队列测试通过。

---

## 2026-09-27 最新：取消M2，M5/M6立即补位，有效40

用户已明确删除M2作为冗余同类模型。M2的8个正式进程已停止并保留partial输出，记cancelled_by_user；原M1/M3/M4的24个PID保持。腾出的8名额交给M5/M6各4项，余下8项等空位自动运行。队列范围通过queue_override.json修订为40，取消旧32→16等待门禁；科学代码与模型/trace配置保持99a65e23。调度器57108bfe，最多32单线程。以下32+16及第二阶段记录均为历史。

---

## 2026-09-27 最新授权：原P1静态32+16立即执行

最新用户覆盖下方第二阶段“正式32未放行”：本轮正式32是**原M1–M4×A2/A3×四trace**，不是K3/Qwen3.8的候选32。8个128-request smoke全过后自动启动，无需额外人工批准；随后无系统性错误追加M5/M6的16。禁止related-work mechanism、GC latency、HBM/SSD及新模型改造。当前8个smoke已启动，00:31UTC为M4/A2、M4/A3两项复核通过，其余6项运行；正式尚待自动门禁。唯一入口和进度见../hbf_p1_static_v1/STATE.md及服务器同名campaign。旧服务保持禁用，两个GPT任务和heartbeat保持停止。

---

## 2026-09-27 当前阶段：hbf_micro第二阶段已交付，正式32未放行

已交付3个参考policy、32,400微场景service table、native Kimi K3/Qwen3.8原语、fast backend、留出分析、完整traceA性能诊断与13/20/26/32/40/52 worker测试。最终建议32单线程workers；不是已启动正式队列。正式32只保留候选配置，混合局部性失败域和粗GC/工作区假设仍需研究复核。报告`research/hbf_micro_v2/REPORT.md`，HBFSim参考评估见同目录docs。
用户已明确允许停止旧任务并保留输出：旧window/arch自动服务禁用，19旧worker已停止；不得根据下面历史记录恢复旧128/512。新性能诊断程序也已正常结束。GPT heartbeat与两工作会话保持停止；后续等待用户新指令，不自动运行正式32。

---

## 2026-09-27 当前任务覆盖说明：HBF micro foundation

最新用户要求先拆清HBF内部与Kimi K3/Qwen3.8数据流，交付独立`hbf_micro`分层基础。**不要启动旧128/512正式矩阵、windowed/exploration矩阵，不发明新机制，不做full detailed co-simulation。** 以下旧campaign计划保留为历史，不能作为继续派发依据。

本轮已通过原有admission_control暂停服务器新增准入；当时49个旧worker保留，未杀进程、未重启、未改冻结结果。GPT heartbeat和两个工作任务保持停止。当前代码分支`research/hbf-micro-foundation`，审计基线`9f937b9517d8f877f84d4bf3210dc4fc350b29f0`。新交付见`hbf_micro/README.md`与`research/hbf_micro_v1/STATE.md`；只做本机小型测试，33项通过。完整FA/HBFlex策略、checkpoint适配、service model校准与系统接入仍为后续，不能宣称完成或真机校准。

---

# 当前实验状态：512格全部入队

最新目标：8模型×4存储×4trace×B200/H100×prefix-off/on×单档节点4QPS=512格。配置与入队已完成，模拟和最终分析尚未完成。QPS扫描、额外缓冲扫描、可选CPU优化e6fe978均不插入本轮。

## 实际队列（启动检查点）

| 阶段 | 当前格数 | 运行 | 排队 |
| --- | ---: | ---: | ---: |
| B200 prefix-off | 128 | 50 | 78 |
| B200 prefix-on | 128 | 0 | 128 |
| H100 prefix-off | 128 | 0 | 128 |
| H100 prefix-on | 128 | 0 | 128 |
| 合计 | 512 | 50 | 462 |

512个case ID/runkey唯一，12个当前科学approval、15个注册描述符（含历史），32个历史已退休批准项已排除，不混计。完整正式结果验收仍0。证据：reviews/FINAL_512_QUEUE_SETUP_REVIEW.json与final_512_registration_inventory.json。

唯一controller PID838963/start114617985，代码a1ff9f6b97ac20966b8799f28326dbc1941c63b2（仅监管修复；科学worker版本保持）；registry SHA b02e0e884b57893ba0d9748b7da477afbd72410ccee7129e1295975892346fae。所有旧50worker/PID/attempt/output/lease保持，无worker信号或重启。

## 自动运行与结果

服务器根/home/kyb/HBFidea/campaigns/hbf_arch_v1；queue/tasks.sqlite3为任务状态，queue/dispatcher_status.json为资源状态，results/<case>/<runkey>/attempt-*为固定版本结果。dispatcher自动按B200 off→on→H100 off→on调度；前阶段已全部启动后空闲槽可以进入下一阶段，不等最长尾完成。
每次运行自动保存manifest/status/progress/runtime、Parquet请求/步骤/算子/资源计数、原始engine输出与session_check。失败保留并继续其他独立case，不自动把失败重跑成成功。manager按新完成批次独立复核后才进入比较/报告。

最多50单线程worker；新worker初始4GB，成熟>=900秒且progress新鲜时按保存/观测RSS峰值加25%计占位。RAM192GB、hostfree48GB、home20GiB底线。所有服务器文件在/home/kyb/HBFidea，不动其他用户/驱动/HBFstudy。磁盘紧张先校验归档完整结果到本机session2/results再释放服务器副本，不能删未归档证据。

## 工作任务与监看

session1/core和session2/pipeline已完成配置交付，保持gpt-6-sol/max，但不持续轮询或扩展可选代码。只在具体代码/队列问题时唤起；不新开工作任务。
manager通过现有tokensimhbf-40每2小时一次紧凑检查，新完整结果批量复核，正常进度变化安静；重要阶段完成、失败、资源异常或需要用户决定才通知。

## 科学口径与剩余交付

- H100 M7 A0 traceA off/on保留全部43058请求，其中4个请求超过单请求容量上界。只有实际匹配预检错误、session自查及manager证据复核后标reviewed_capacity_limited；全请求unreached、性能指标null，不算性能成功、不删长请求。
- Prefix对比是完整prefix服务策略（状态恢复、配额、物理页、写入/恢复时序、内容放置），不单独归因于命中率。H100 A0 stateful快照8GiB，B20016GiB；跨平台on须注明该预算差异。M7/M8有效非KV quota0。
- 旧部分B200代码dirty-writeback后的按tensor_class读/服务/排队拆分不用于跨版比较；独立总量保留。跨版低精度GPU能耗未经认证，组件能耗缺参为null。全部新硬件结果是标注假设的分析式预测，不继承A6000真机误差保证。
- 剩余任务：全部512运行/容量结果；逐case双重结果核对；异常归因；完整结果归档及研究分析交付。仅入队完成不能结束项目监看。

## 最新用户每小时巡检要求
每1小时由manager采样一次共享快照manager/tmp/hourly_status_latest.json，再唤醒session1/session2各做一次有界检查（仍sol/max）。session1看模型/数值异常及新结果内容；session2看队列、资源和结果收集，保持唯一dispatcher。共享快照避免重复SSH/测试，无变化简短记录后结束本轮，不能恢复持续轮询或可选CPU/QPS支线。覆盖旧2小时、仅异常才唤醒的安排。

## 最新监管纠正
保留每小时manager轻量巡检；不再每轮自动唤醒两个任务，只有真实失败/停滞/资源压力/新完整结果才让对应任务处理。慢因已用既有CPU剖析与50/50前进的快照分析，现阶段不增加基准、优化或冻结版本切换；e6候选仍封存。覆盖上一条固定每小时双任务唤醒安排。

## 最新三天硬期限
用户要求最多三天，当前进入针对异常慢实现的紧急有界诊断/必要修复。原虚拟时间速率外推不能视为可靠512完工预测。session1查冻结M5/M6 A3核心热点，session2查实际请求/输出进度与writer/事件放大；manager核算72h预算并集中复核数值等价方案。当前50保留，不热改/重启，不静默删trace/请求/模型或改QPS。若无法在完整512范围下达到三天，提前明确报告与具体取舍，不等到截止才说。内部保守截止2026-09-28 18:00北京时间，尚未证明可达。

## 紧急修复集中复核结果
本机组合候选 23f272cc8cd2b1f53ab4a856eab14d257be2283f 已通过经理集中复核：压缩KV缓存索引、counter单次JSON序列化、校验器精确列投影/Arrow谓词、权威请求/output进度及finalizing/validating阶段。见reviews/URGENT_CPU_ONLY_INTEGRATED_REVIEW.json。仍未部署服务器，也未重启/热改任何现有worker。session2准备仅替换未开始任务的准确版本/manifest/配对引用迁移方案；不自动执行。
首个当前正式完整engine结果M4 A3 traceB（ad34a834）已成功172800请求/15833228输出，engine墙钟58871.8秒；旧进程正在全表结果自查，仍非manager已接受终态。不得与同case ID的历史失败attempt混淆。
修复后的M5/M6批量形状仍慢，三天完成全512没有吞吐证据；此前几百天线性虚拟时间外推已撤回为不可靠全矩阵预测。已向用户提出期限与完整trace取舍澄清，未答复前维持完整范围，不静默抽样/截断。

## 正式结果校验的超时误判已修复并上线
唯一controller已从5708/PID520164受控替换为a1ff9f6b97ac20966b8799f28326dbc1941c63b2/PID838963/start114617985。只改监管：正式worker总龄超过24h且事件progress过旧时发布stale_worker_alerts交manager核查，不再自动TERM/KILL；pilot时限行为保持。不能把CPU活跃等同成功，告警仍需按实际阶段处理。session2执行后manager独立核对，原50worker的PID/start/UID/attempt/output/code/lease全部保留，0信号/0重启，registry b02e0...不变；证据reviews/FORMAL_WATCHDOG_HANDOFF_LIVE_REVIEW.json。
这不是CPU科学候选23f272c的部署，也没有迁移462待启动格或缩短trace。M4完整engine结果继续旧校验流程。预留约197GB超过192GB准入预算时继续暂停新增，实际可用RAM约92GB，不能抬预算或杀现有进程。

## 用户追问加速是否已生效后的继续执行
实际50running/462pending，1格engine完成仍校验；只上线watchdog，CPU加速尚未部署。必要技术修复已有授权，不能把抽样尚未答复当作全部加速工作的阻塞。session1对pending适用411/979/5708作索引最小回补；session2对六个pending科学来源作writer/checker/progress最小回补并组合，整批给出新精确manifest、配对引用和操作脚本供manager集中审阅。避免共同最新C带入其他科学变化，复用已过证据，不新增可选优化或长pilot。仅staging允许，队列替换仍待manager确切科学与操作批准；现有50不重启，完整trace不改。

## 34. 最新用户要求：四波自主运行，不再消耗GPT定时监管额度
用户要求服务器程序自动推进、校验和收集结果，按每波128组织：H100 prefix-off → H100 prefix-on → B200 prefix-off → B200 prefix-on。覆盖此前B200优先顺序。原已启动50个B200任务保留，腾出的槽先H100；不能为重排而杀/重跑已有任务。四完整trace、8模型、4存储、节点4QPS与512总范围保持，不执行未同意的抽样。时间有限时优先交付H100完整波次及已完成结果，不把抽样澄清当自主部署阻塞。
本轮经理一次审阅全部科学版本/配置与自主程序；每case之后由程序执行独立第二次检查，必须标automated_independent_review，不冒充GPT逐例人工审阅。失败/不完整/容量不可行明确区分，性能null规则保持，机器检查通过不等于科学模型已真机校准。程序自动写四波progress、机器可读结果/校验收据、汇总与使用说明，不调用任何LLM/API。唯一dispatcher、max50、RAM192GB、hostfree48GB、home20GiB、全路径/home/kyb和保留冻结输出规则不变；监督程序可恢复控制器，不能偷偷重复case或热改worker。
session1做独立autonomous_results.py复核/收集/报告模块；session2完成六冻结来源CPU最小回补、精确待启动迁移与四波自主controller/supervisor部署；经理集中验收与管理当前入口。自主运行真实接管并确认可靠后，暂停本线程GPT heartbeat，两个工作任务结束等待，以省额度；不要求用户之后继续用GPT才能推进实验。已有采样问题未获回答且不阻塞该方案。

## 35. 最新明确答复：三天后继续，直到512格全部结束
用户对三天截止策略明确选择“继续自动运行，直到512格全部结束”。覆盖此前未答复时三天停新增的可逆默认与旧硬期限的停止含义。生产新增任务截止设为null/disabled，按H100 off/on→B200 off/on四波推进全部512；失败、不完整和容量受限仍单列，不能伪装性能成功，不自动重启/重复失败case。可以保留用户手动暂停新增/继续入口。程序接管验收后暂停GPT heartbeat，不需要GPT留到512完成；数据与详细分析留给之后。

## 37. 最新纠正及最终交付：512格由程序自主推进
用户澄清此前不是让任务停在未部署状态，而是要求完成“只需等待”的自动脚本。本轮由主任务单独完成接管，没有重启其他GPT会话。当前全部512格精确绑定并登记，四波各128：H100 off→H100 on→B200 off→B200 on；所有临时hold清空，新增准入open，无日期截止。已启动B200保留，空位先H100。
控制器1bd/PID977882；常驻监督+修正后的独立复核版本2d6c23ce2b6f2443209a5c05671a9c0f4d84c587，systemd用户服务hbf-arch-autonomous.service已active/enabled，kyb linger=yes；不依赖SSH会话或Codex存活。最终registry b684a4eadf8dd04847ffa50f710f460f3e1889493df8e511ed5809f583a2aa6b，最终inventory SHA4779e07bb8110750f9baad297dba02cee6b5cf50aa50a44ec3a11d225932279b。首次真实自动二查2格通过、0拒绝，50运行、460排队；旧身份冗余字段误拒已修正并实测，不改原始实验结果。
本机独立归档任务tokensimHBF-LocalArchive已安装（登录启动、5分钟恢复、单实例），完整复制并校验后才释放服务器4大表，保留请求表和元数据；只考虑WSL/Windows D盘较小空余并预留20GiB。桌面有查看进度与实验结果快捷方式，说明D:\HBFidea\自动实验\使用说明.md。电脑须开机登录联网才能本地归档；服务器模拟独立运行，低盘/资源不足会暂停新增并保留证据。
两个Codex heartbeat tokensimhbf、tokensimhbf-40均保持PAUSED；两个工作会话停止，无需任何GPT继续逐case推进。实验结束/失败/容量受限由机器报告，不能把未完成或容量失败当性能成功。不得因为还有460待跑就擅自恢复GPT定时监管。以后用户问进度可运行已有无LLM查看脚本，不重新造审批/调度链。

## 38. 2026-09-26最新纠正：原第三波改为第一波，其他波自动接续
用户明确“只是调整一下顺序，不是让你停下来其他的波”，即原第三波B200 prefix-off提到最前，全部512格继续。当前顺序：B200 off128 → H100 off128 → H100 on128 → B200 on128。每波待运行和运行/校验任务全部结束后自动进入下一波；此前已启动1格H100继续运行，不杀、不暂停、不重启。禁止恢复上轮误解的其他384格长期hold或完成后等用户再放行。
误解期间临时384个新增hold已全部撤销；暂停进程代码未部署，未发送任何worker信号。当前控制与收集版本54bee8a64790fefa0e64822a2afb917630b9fa77，唯一dispatcher PID1208123，supervisor PID1208104，服务active、准入open、hold0，50原worker身份/attempt/output/科学版本保持。25项调度/自动结果/监督检查通过，现场复核见manager/code/research/campaigns/hbf_arch_v1/reviews/WAVE_REORDER_20260926_LIVE.json。
已核对全部459个尚未启动的case均绑定已批准的6种CPU提速版本；当前B200 off排队76格同样全部使用提速版。已运行50格保留当前版本及进度，不把它们描述成全部已加速。科学registry和512格配置未改。进度页已改显示顺序与波次编号（原第三波现标第一波），自动归档与无GPT推进继续，两个GPT heartbeat保持停止。现场快照3复核通过、50运行、459待运行；B200 off为3/49/76，H100 off为0/1/127。

## 39. 2026-09-26用户授权：检查49个运行B200，低进度切换提速版
用户明确要求“如果进度很低立马停止并切换到提速版本，但是如果进度接近一半就继续，不要干涉”。该授权仅覆盖此轮核实为低进度的运行任务，替代此前这些任务禁止重启的约束；不能推广为自动反复重启其他任务。
49格旧版未记录实时完成计数，按每格完整trace和progress最大事件时间计算已到达请求/对应输出需求的严格完成比例上限。两上限均<25%的45格已在发送信号前重新核实，随后SIGTERM并留10秒收尾，仍在运行的39格定向结束；5个其他原进程（4个B200+1个H100）身份/attempt/output完全保留。四个B200保留项为M4 A2 thinking、M4 A3 coder、M1 A2 thinking、M3 A2 thinking；较高上限不声称为实际完成率。旧输出保留，旧队列身份标superseded_cpu_upgrade，不能混进当前失败/成功数。
45格以各自冻结科学版本为基础做CPU最小回补，包含writer/checker/progress；M5/M6另回补已验证压缩KV索引。新增5种版本9968a4d2/50131c7c/45eae0e6/d7c5e1df/7b0388d2，A0复用84532dbe；5组共50项写入/校验测试通过，已过原冻结源数值等价证据复用。每格完整物理/流量字段及绑定文件SHA保持；只换代码与准确身份，不缩trace。
B200 on128配对身份同步重绑，保持原已加速on代码733fd5a5及prefix科学策略。新当前512 inventory registry=04d602e4ccd388d67c2751c2371aa4d4c197e7aab6e2d50af0187d93b92143a2，raw SHA=31cd6258d20f3d2c7443852e59079ea13acd2c661407e0b06b4565e58c42a05b。服务重新接管，dispatcher PID1361485/start117100223，supervisor PID1359931；控制代码仍54bee8a，旧顺序B200off→H100off→H100on→B200on保持。现场首轮39运行/470排队/3完成，45替换中34运行11等待内存名额；自动collector exit0，告警和当前失败均0，4个B200+1个H100保持。后续自动补位，不需要GPT轮询。
完整逐项报告在D:\HBFidea\自动实验\运行实验进度与切换记录-20260926.md及同名CSV；经理证据reviews/low_progress_restart_20260926；服务器报告reports/cpu_restart_20260926。现有自主归档和两个GPT heartbeat停止状态不变。

## 40. 2026-09-26路由复用已补齐，QPS先讨论
用户明确要求补齐路由复用，随后澄清希望讨论调整QPS。M1/M2冻结源50131c7c已精确回补既有5f6464b单步不可变路由共享实现，候选3e9b3cfb073a4cdbd3df0b617a0dd3da901fc7fa；9项针对性测试通过。实际engine动态步对照：M1/A2 prefill1.22倍、decode1.17倍；M2/A2 1.12/1.23倍；M2/A3 1.67/3.49倍。三组各prefill+连续3decode的模拟延迟、资源事件、计数、缓存状态序列化SHA完全一致。单步形状测量，不代表整trace加速。
候选已提交私有分支research/hbf-route-reuse-501，并在服务器releases中准备干净版本；未更改manifest/队列/运行worker，没有热改或再次重启。当前QPS继续4，既有自动程序继续。用户正在讨论是否调整QPS，先定方案，再集中安排必要的准确版本/配对绑定和切换，避免因版本与QPS连续重跑。不能把已准备版本写成运行中已生效。
证据research/campaigns/hbf_arch_v1/reviews/route_reuse_20260926；用户报告D:\HBFidea\自动实验\路由复用修复与QPS讨论.md。QPS短段比较仅是讨论建议，未获批准新增扫描；不自动恢复旧十档QPS范围或GPT监看。

## 41. 2026-09-26用户批准的1/4/8 QPS短段诊断已完成
用户同意先做少量短段对照。已在本机CPU4/6各单线程完成M4/A2、M2/A3×1/4/8共6个非正式诊断，均使用已修路由版本3e9b3cf，不改变服务器运行和512正式范围。固定traceB原始3600秒后连续8请求，3791输入/634输出token，三档仅按比例缩放到达间隔；6格均8/8完成、634输出守恒。
M4/A2三个QPS都batch1、634步、CPU约11.3秒。M2/A3：QPS1/4/8的CPU分别78.78/68.27/61.51秒，平均decode batch1.27/1.64/2.20；4→8仅减少约9.9%CPU时间，模拟E2E增加约2.1%。所有waiting样本0，没有覆盖过载/稳态。该冷启动短片段采用轻量日志，不是完整trace性能或总工期预测。建议保留正式4 QPS；未授权自动修改QPS、扩展扫描或据此重新启动当前任务。
证据reviews/qps_short_20260926；用户报告D:\HBFidea\自动实验\QPS短段对照结果-20260926.md和CSV。现有512队列继续自动运行，路由补丁仍准备状态，尚未切换运行worker；GPT heartbeat仍停止。
