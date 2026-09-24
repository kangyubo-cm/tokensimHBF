# 当前任务与不可遗忘后续

权威运行状态见 MANAGER_STATE.json。当前逻辑矩阵为128个B200 prefix-off case；已批准32个P1实验组，其中M4/M1/M2共24个运行，M3的8个排队，尚无完整case通过最终验收。唯一dispatcher PID3577119，24个单线程worker上限，192GB RAM预算；服务器本任务全部文件在/home/kyb/HBFidea。此前版本与失败证据保留，不重跑或覆盖冻结输出。

## 当前分工
- session1：完成M5独立稀疏注意力/压缩/indexer/精度/TP账本与runtime整批交付；5da9632只是源码基础，不能批准正式运行。保持TP4×DP2、EP1的显式研究映射。M6来源资料已由session2整理供后续复用。
- session2：先做一次本地温热decode CPU热点诊断，量化TP多次确定性路由等重复工作，仅提出精确等价优化；不改活worker、不重跑已通过长pilot、不降低科学精度。之后补齐A1 SSD延迟/小IO/共享链路参数依据。维护唯一队列，完成case后自查、保存配置与原始数据、按需要归档。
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
