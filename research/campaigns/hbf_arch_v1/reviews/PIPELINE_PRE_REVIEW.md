# Pipeline首轮代码审阅（冻结批次待交付）

候选47fe9aa/c4148a2：trace/matrix输出已经通过独立原始输入核对，无需重复；当前writer/schema/matrix仍有session2在写的改动，等其小批自查提交后一次完整集成。

初读writer发现正式使用前必须落实的检查，已交session2：
- 每个成功request逐ID验证输入/要求输出/实际输出与时间因果，不能只靠总体token守恒。
- 到达字段与final字段冲突不能静默接受。缺字段可从arrival补，矛盾字段要报告。
- 旧输出或partial默认拒绝覆盖，恢复需明确resume/attempt路径。
- operator聚合责任、紧凑step与有界详细事件必须明确；pilot衡量真实core-to-Parquet日志体积/RSS/I/O。
- 已到达未完成请求与未到达计划分开，目前writer设计方向正确。

两session仍active，未签正式approval。没有重复运行已通过的269681条trace核对，也未创建新工作会话/队列。
