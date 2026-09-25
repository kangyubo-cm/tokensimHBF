# 当前任务与不可遗忘后续

权威运行状态见 MANAGER_STATE.json。首批P1共48格已登记：M1–M5共40个运行，M6八个排队；M7另八个P3已登记排队，总获批56。尚无完整正式case通过最终验收。唯一dispatcher PID4051001，40个单线程worker上限，初始预留4GB、RAM预算192GB；原24worker全部保留未重启。服务器全部任务文件位于/home/kyb/HBFidea。

## 当前分工
- session1：M8修正已通过；A0 HBM修正已在0923eed通过8项经理检查，等待32格配置/代表性短pilot，继续A1与完整prefix-on恢复，不等服务器结果。CPU0,2、单线程小测试。
- session2：40worker扩容已完成；M7已登记；M8改用TP-local workspace修正049b81a进行一次替代完整原请求A2 pilot与P3八格绑定，原2f/row59保留历史不批准，并行实现prefix-on128配对manifest/结果比较接口，默认能力pending，不提前执行。CPU4,6、单线程小测试。维护唯一服务器队列、完成case自查与归档。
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

最新用户提速要求已经同步AGENTS第28节及自动监看：服务器目标40，本机两个session各2CPU位；M7另8格P3已获批，总获批56，但应在24→40接管结束后登记，不能与接管同时修改registry。

A0 db09898集中审核要求：HBM resident状态须与scheduler抢占/重算/释放一致；可知KV/state按真实结构计量，无法确定方向的总traffic明确total-only/null，不机械对半或虚构dummy KV。保留整步HBM下界近似，见A0_CONCENTRATED_REVIEW.json。

监看模板持久化修复：同一主任务的新heartbeat tokensimhbf-40已核实包含40worker/本机4CPU规则；旧tokensimhbf已暂停，仅新版启用。

A1 SSD候选13bd74a与prefix-on配对接口17c2fd7已交付待经理集中审核，均未批准正式运行；128配对模板目前只是reference-only、formal-ready0。

新稀疏DMA物理页边界已在独立60e6482修正、15项经理检查通过：只拆原本会越界的wave，保留可成功旧波行为。M5健康运行版本不热改不重启；M6旧8个未启动runkey先hold，修正后以准确新manifest替换准入。控制器hot hold与priority-first补丁正在最终竞态修正后接管，hold文件存在不代表旧405controller已生效。
A0完整数值pilot已完成tokens但导出因snapshot缺失失败；730ef18补snapshot和busy语义，原失败保留，用最终微型export+已有数值证据组合验证。A1 IO command单位/mixed重叠/曲线合同按集中review修正。

控制器f128157/PID10242已生效：保留40worker并续租，原M6八runkey held pending0，等待最小60e6482修复版重新绑定。M8 corrected049八格P3已通过最终审核并签m8-prefix-off-049b81a-20260925-01；旧2f/d61从未批准。总逻辑审核记录64格，但M6旧版暂缓且完整case仍未完成。


## 2026-09-25 A0/A1 batch integration and corrected M6 dispatch

- M8 eight P3 and corrected M6 eight P1 registered; old M6 exact8 retired unstarted. Forty prior worker identities preserved;64 logical HBF cases registered,40 running and24 pending at receipt.
- A0 core6fb accepted after9 campaign tests and direct reads of two complete pre-export streams plus two tiny final-export fixtures. No full numerical rerun; S2 finalizes32 remote-path cases locally during SSH handshake refusal.
- A1 core96f437e accepted,27 focused checks; S2 prepares eight-model ledgers and one necessary original-request functional pilot.
- Prefix pending comparison interface17c integrated asd135363,2 tests pass. Runtime3011ca6 remains unapproved: snapshot write/restore physical ownership must match, including sparse history; S1 fixes with clean prefix-only delivery. Paired128 still mandatory.

- A0 full32 final configuration approved: commit6fb23f3, manifestc54b5f74..., approvala0-prefix-off-6fb23f3-20260925-01. 38 unique Git assets and paired controls independently pass. Session2 may upload/verify remote files and append once SSH accepts connections without another approval round.96 logical cases now approved,64 registered; no new complete result claimed.
