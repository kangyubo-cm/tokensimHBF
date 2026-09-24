# 当前任务与不可遗忘后续

当前优先：session2将本次服务器campaign/环境/tmp/cache迁到/home/kyb/HBFidea；两session联调M4:A2/A3可运行小批，集中复核后先跑符合条件的HBF case，不等待全部模型。附加指标缺失明确标注，不拖主路径。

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
