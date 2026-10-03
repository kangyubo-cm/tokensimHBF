# Autonomous program deployed


## 37. 最新纠正及最终交付：512格由程序自主推进
用户澄清此前不是让任务停在未部署状态，而是要求完成“只需等待”的自动脚本。本轮由主任务单独完成接管，没有重启其他GPT会话。当前全部512格精确绑定并登记，四波各128：H100 off→H100 on→B200 off→B200 on；所有临时hold清空，新增准入open，无日期截止。已启动B200保留，空位先H100。
控制器1bd/PID977882；常驻监督+修正后的独立复核版本2d6c23ce2b6f2443209a5c05671a9c0f4d84c587，systemd用户服务hbf-arch-autonomous.service已active/enabled，kyb linger=yes；不依赖SSH会话或Codex存活。最终registry b684a4eadf8dd04847ffa50f710f460f3e1889493df8e511ed5809f583a2aa6b，最终inventory SHA4779e07bb8110750f9baad297dba02cee6b5cf50aa50a44ec3a11d225932279b。首次真实自动二查2格通过、0拒绝，50运行、460排队；旧身份冗余字段误拒已修正并实测，不改原始实验结果。
本机独立归档任务tokensimHBF-LocalArchive已安装（登录启动、5分钟恢复、单实例），完整复制并校验后才释放服务器4大表，保留请求表和元数据；只考虑WSL/Windows D盘较小空余并预留20GiB。桌面有查看进度与实验结果快捷方式，说明D:\HBFidea\自动实验\使用说明.md。电脑须开机登录联网才能本地归档；服务器模拟独立运行，低盘/资源不足会暂停新增并保留证据。
两个Codex heartbeat tokensimhbf、tokensimhbf-40均保持PAUSED；两个工作会话停止，无需任何GPT继续逐case推进。实验结束/失败/容量受限由机器报告，不能把未完成或容量失败当性能成功。不得因为还有460待跑就擅自恢复GPT定时监管。以后用户问进度可运行已有无LLM查看脚本，不重新造审批/调度链。

Acceptance: reviews/AUTONOMOUS_FINAL_LIVE_ACCEPTANCE.json. Exact configuration and metadata under autonomous_delivery/. No GPT follow-ups required.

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
