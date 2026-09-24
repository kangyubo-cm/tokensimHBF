# 当前任务与不可遗忘后续

权威运行状态见 MANAGER_STATE.json。当前逻辑矩阵为128个B200 prefix-off case；已批准32个P1实验组，其中M4/M1/M2共24个运行，M3的8个排队，尚无完整case通过最终验收。唯一dispatcher PID3782894，24个单线程worker上限，192GB RAM预算；服务器本任务全部文件在/home/kyb/HBFidea。此前版本与失败证据保留，不重跑或覆盖冻结输出。

## 当前分工
- session1：完成M5集中修正余项。333d8db已修MoE工作量、W4A8、TP dtype、同stack布局，但经理129-token反例仍发现评分/通信形状、新groups读取、query工作区执行及按请求拆预算不一致；按reviews/M5_CORRECTION_BATCH_REVIEW.json整批修正。M6来源/Engram组件留待之后，不提前启用runtime。
- session2：并行准备M5 A2/A3四trace的8case配置与TP4×DP2账本，等最终核心通过再做一次最小真实trace pilot和commit绑定；维护唯一队列、完成case自查与归档。未启动M3的优化接入已完成，不重复操作；24个原worker继续原版本运行。
- manager：只审完整新批或明确缺陷修复；复用已过且未变的证据。独立复核每个完成case，之后才纳入正式比较。

## 已完成的进入实验条件
- [x] 128-case设计草案与四trace共269681条原始记录逐行核对；到达顺序、hash、长度保持，节点总4QPS。
- [x] M4纯GDN2 A2/A3：页切分与首异常传播修复，8case正式批准并运行。
- [x] M1/M2：独立逐token MoE路由、权重/专家阶段消费、异构层预算、长KV逐块消费；16case批准并运行。
- [x] M3：准确BF16/FP32权重、KDA/MLA、首层Dense/26MoE与正确门控/标签；8case批准入队。
- [x] 同一dispatcher支持独立不可变批次，20→24扩展保留所有旧PID/attempt；Git和审批按准确commit/manifest隔离。

## 必须完成的剩余范围
- [ ] M5/M6/M7/M8完整模型/精度/硬件runtime及审查。
- [ ] A0原生HBM与A1 HBM+PCIe SSD路径、配置和相应验证。
- [ ] P1：48个新模型HBF实验组全部完成并双重复核（32已批准不等于已完成）。
- [ ] P2：48个传统存储对照。
- [ ] P3：32个空白模型对照。
- [ ] 每个case完成后session2自查、manager复核；解释异常、保留所有失败和版本证据。
- [ ] **必做：prefix-on完整递推/卷积/压缩器/indexer等状态快照与同边界恢复。**
- [ ] **必做：B200 prefix-on配对128case，和prefix-off分开保存。**
- [ ] H100采用相同通信控制参数的单档平台比较。
- [ ] 后续10档QPS及必要的缓冲/命中率敏感性，按资源分批推进。

首轮prefix-off，后续prefix-on不是可选项。32个已批准case仅是首批的一部分，不能宣布整个项目完成。原始SQLite blocked计数包含多份manifest的重复未批准格，科学状态始终按逻辑128格及对应批准版本归并。

硬约束澄清：先前探索的“终止未完成M1/M2再换优化版本”方案已撤回，不执行。速度优化只对尚未启动的case和后续新任务生效；dispatcher可在保留所有worker的情况下受控接管，不能把调度器接管扩大成运行case重启。

路由复用优化已只部署给未启动M3：旧7e八格为superseded_unstarted/attempt0，新5f八格pending/attempt0；24个原实验PID、attempt、输出路径与lease ID全部保留，没有worker信号或重跑。科学逻辑case总数仍32个获批，不把两个M3版本重复计数。当前M5须先完成一次集中审阅指出的计数、W4A8、索引通信、压缩状态阶段和堆栈布局修正。

等待最终核心期间，session2只读复用M7 Kimi-K2.7-Code现有固定来源，整理量化/模块/TP8与MLA差异；M5最终交付优先于该支持准备。
