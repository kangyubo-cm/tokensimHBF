# 核心hook提交4b9e202的主会话审查

状态：基础方向接受，集成等待实际trace字段传递补丁；不是正式性能实验通过。

已逐段检查提交中的事件sink、步骤保存条件、显式prefix_cache及DP亲和。未配置sink时保留原步骤行为；配置sink后仅按retain_steps决定保留列表，避免完整trace堆积。显式prefix-on对未实现递推快照的模型拒绝，首轮off可继续。

需要修复：
1. 新Request.session_root_id尚未由workload/loaders.py与UserRequest.to_request传入。真实JSONL计划会丢失root，退回逐turn chat_id，不能因直接构造Request的测试通过就认定完整输入链正确。
2. request.arrival_timestamp在prepared plan中是缩放后时间，不能在事件中标为source_arrival_s；需保留source_timestamp原始字段并明确缺失值。
3. 实际trace root为整数0、parent_chat_id=-1；root=0不能因布尔or判断被忽略。要求有真实JSONL加载的多turn测试覆盖零root与不同原/模拟时间。
4. 失败/超时final补齐交session2 runner负责，与session1明确数量和未到达请求语义。

本次未运行不完整输入路径的重复测试，等待补丁后在独立管理工作树执行直接回归。
