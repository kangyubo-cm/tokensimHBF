# GDN2核心切面主会话复核

来源7fa79d2、789b378；已合入研究集成工作树2de333b，尚未正式放行。

确认：完整参数1,450,096,416；选定FP32 rates后载荷2,900,267,136 B。矩阵态18,874,368 B，加短卷积663,552 B，总state19,537,920 B/request。历史KV逻辑流量与物理块为0，state独立统计且分配器仍扣容量。源ID已补齐。

主会话在独立冻结snapshot复现pure-SWA误归零KV的回归，已由789b378改为依据full/sliding层类型；专项测试通过。然后恢复232个缺失的算子数据文件，仅63,261,407 B，从现有发布维护副本取得并按manifest核对，无下载、无代码覆盖。

完整核心286项测试：266通过，20个接口兼容失败。17个旧cache stub缺新字段，3个debug回调adapter不接受worker参数。错误已分组反馈session1，不将失败忽略或宣布全套通过。日志GDN2_CORE_REGRESSION.log，机器收据GDN2_CORE_REGRESSION.json。

下一步：小接口补丁、复核测试；session1继续有限缓冲/资源路径，session2继续pipeline。generation递推核的实际执行精度与prefill chunk成本要显式区分/声明，不能仅凭激活dtype就认定全部BF16 Tensor Core峰值。A2/A3仍未支持，M4不因此被放行到正式HBF矩阵。

## 最终接口修复验收

ce72032补丁恢复旧cache/debug adapter兼容。主会话集成到b1341d1后完整286项回归全部通过，72.435秒，日志GDN2_CORE_REGRESSION_FIXED.log及JSON收据。此前失败日志保留，不能误读为当前失败。a4f5712资源流水线未集成，其数据因果问题另见MEMORY_FABRIC_CAUSALITY.json，正式HBF矩阵仍未放行。
