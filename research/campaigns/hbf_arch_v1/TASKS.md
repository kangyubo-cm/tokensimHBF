# 当前任务与不可遗忘后续

当前优先：M4 A2/A3×四全量trace的8个case已在修复页切分边界错误后重新批准（a4664f2，manifest a9d5a46f）；8个case已由唯一dispatcher PID3475616运行（已无重跑接管），保留旧失败attempt。session1并行补齐M1/M2。服务器目录迁移已完成，全部本任务运行文件/环境在/home/kyb。集中交付、一次复核，不重复未变检查。

- [x] G1a 128-case草案控制参数与四trace共269681条逐行独立复核；GDN2完整权重口径修正。
- [ ] G1b 最终模型/硬件runtime profiles、精度账本、共同schema冻结；正式配置复核。
- [x] G2a 核心hook/GDN2与接口完整286项回归通过；资源原语11项及因果反例通过；pipeline14项及queue反例通过。
- [x] G2b 6个远端非正式pilot/5003请求由session自查及主会话逐ID复核通过。
- [ ] G2c 完整有限缓冲/状态换出/算子phase记录/正式能力完整性/8模型路径及相应验证。
- [ ] G3 集成代码冻结、128-case配置逐项复核、主会话approval。
- [ ] P1 B200 prefix-off 48个HBF实验组。
- [ ] P2 B200 prefix-off 48个传统存储对照。
- [ ] P3 B200 prefix-off 32个空白模型。
- [ ] 每个case session2结果自查及主会话复核，解释异常，保存全部配置/失败。
- [ ] 必做：prefix-on完整递推/卷积/压缩器/indexer快照与恢复语义实现验证。
- [ ] 必做：B200 prefix-on配对128个case，与prefix-off分组保存。
- [ ] H100共同通信profile单档，平台比较。
- [ ] 10档QPS及针对现象的缓冲/命中率敏感性，按资源分批安排。

前两阶段完成不能宣布所有研究完成；prefix-on是用户明确要求，不是可选建议。

当前执行进度：P1中8个M4 case运行，尚无完整case验收；其余模型未批准。session1补齐M1/M2可运行HBF路径与独立逐token合成路由。单dispatcher多批次接入已完成，八个活worker/PID/attempt不变；后续批准批次可直接追加registry填空闲资源。

M1/M2新增16-case正式批准已签发：b5f74c7 / manifest bf634082，完整源trace与参数未变，20个唯一profile文件及32份逐rank账本复核通过，两组最终真实短回放完整成功。session2热追加现有单dispatcher，目标20并发；与既有M4共24个逻辑case获批，完整case结果仍逐个验收。session1继续M3。

实际执行已核对：单dispatcher PID3475616保持不变，M4原8个加M1/M2新12个，共20个worker运行；M1/M2的4个traceB case排队，全部24个获批case均保留独立代码/配置/attempt。原始队列两manifest的blocked232含重复未批准格，不代表研究矩阵扩大，逻辑矩阵仍128。

最新资源扩展（已复核）：dispatcher3577119以同控制器/相同科学release接管全部20个旧worker，PID/attempt/输出未变；仅新增4个已批准traceB，当前24个获批case全部运行、0排队。依据26物理核现场CPU轻竞争、IOwait0与充足RAM，仍受192GB预算约束。M3核心已通过7项集中验证，等最终短回放/8case绑定。

M3已正式批准8case：7e41ae3 / manifest6bdd2604，KDA/MLA及精度标签已纠正；完整791/532真实请求证据因仅metadata差异复用，最终版本tiny fixture验证标签。当前24并发已满，新8个追加同队列等待资源；逻辑获批总数32/128，所有完整case最终结果仍需双重复核。
