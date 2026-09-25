# 当前任务与不可遗忘后续

权威运行状态见 MANAGER_STATE.json。当前逻辑矩阵为128个B200 prefix-off case；首批48个P1实验组已全部获批，其中M4/M1/M2共24个运行，M3/M5/M6各8个排队，尚无完整case通过最终验收。唯一dispatcher PID3782894，24个单线程worker上限，192GB RAM预算；服务器本任务全部文件在/home/kyb/HBFidea。此前版本与失败证据保留，不重跑或覆盖冻结输出。

## 当前分工
- session1：M7核心d2c839a通过集中审核及19项检查；继续M8精确mixed-FP8/BF16 Dense/GQA有限HBF实现，复用session2来源，保持独立版本。
- session2：M6登记已完成；随后M7基于d2c839a做一次最短必要完整原请求A2 pilot和八格P3最终绑定。提取请求必须在pilot元数据明确时间原点并按loader同样映射核验，正式validator仍严格不变。旧48案按唯一队列和完成后双重复核流程执行。
- manager：只审完整新批或明确缺陷修复；复用已过且未变的证据。独立复核每个完成case，之后才纳入正式比较。

## 已完成的进入实验条件
- [x] 128-case设计草案与四trace共269681条原始记录逐行核对；到达顺序、hash、长度保持，节点总4QPS。
- [x] M4纯GDN2 A2/A3：页切分与首异常传播修复，8case正式批准并运行。
- [x] M1/M2：独立逐token MoE路由、权重/专家阶段消费、异构层预算、长KV逐块消费；16case批准并运行。
- [x] M3：准确BF16/FP32权重、KDA/MLA、首层Dense/26MoE与正确门控/标签；8case批准入队。
- [x] 同一dispatcher支持独立不可变批次，20→24扩展保留所有旧PID/attempt；Git和审批按准确commit/manifest隔离。

## 必须完成的剩余范围
- [x] M5 A2/A3核心、一次完整原请求pilot和8case配置复核通过；正式完成情况另计。
- [x] M6 A2/A3核心、已解释时间原点的功能pilot和8case最终配置审核。
- [ ] M7/M8完整模型/精度/硬件runtime及审查。
- [ ] A0原生HBM与A1 HBM+PCIe SSD路径、配置和相应验证。
- [ ] P1：48个新模型HBF实验组全部完成并双重复核（48已批准不等于已完成）。
- [ ] P2：48个传统存储对照。
- [ ] P3：32个空白模型对照。
- [ ] 每个case完成后session2自查、manager复核；解释异常、保留所有失败和版本证据。
- [ ] **必做：prefix-on完整递推/卷积/压缩器/indexer等状态快照与同边界恢复。**
- [ ] **必做：B200 prefix-on配对128case，和prefix-off分开保存。**
- [ ] H100采用相同通信控制参数的单档平台比较。
- [ ] 后续10档QPS及必要的缓冲/命中率敏感性，按资源分批推进。

首轮prefix-off，后续prefix-on不是可选项。48个已批准case是首批P1，仍不是实验完成，不能宣布整个项目完成。原始SQLite blocked计数包含多份manifest的重复未批准格，科学状态始终按逻辑128格及对应批准版本归并。

硬约束澄清：先前探索的“终止未完成M1/M2再换优化版本”方案已撤回，不执行。速度优化只对尚未启动的case和后续新任务生效；dispatcher可在保留所有worker的情况下受控接管，不能把调度器接管扩大成运行case重启。

路由复用优化已只部署给未启动M3：旧7e八格为superseded_unstarted/attempt0，新5f八格pending/attempt0；24个原实验PID、attempt、输出路径与lease ID全部保留，没有worker信号或重跑。这次历史M3切换没有增加科学逻辑case数。现加上M5共40个获批，live registry已登记48个；不能把两个M3版本重复计数。

M7只读来源支持已完成并交session1复用；尚不是已实现或获批的runtime。

M5新增8case已绑定3ad54a2与manifest24a860e4获批；首个791/532完整原请求532步通过经理二次回放结果复核。尚无完整正式case被视为完成。

M6八格已准确绑定792e72a和manifest4e3f61e5获得审批；首批P1六模型×A2/A3×四trace的48格全部具备执行条件。正式完成数仍按实际完整case验收计算。

首批48个P1 case均已登记同一dispatcher：24running、24pending；M6登记核对见M6_REGISTRATION_REVIEW.json。未新增正式完成或本次失败，不重复启动已有case。
