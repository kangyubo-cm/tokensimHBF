# 当前实验进度与接续 — 2026-09-30
完整完成24/56：M1、M3、M4各8项。正式运行10项（8项服务器、2项本机），另有M6两项128请求检查；尚未运行的22正式项均已配置、绑定owner并排入自动队列。
14:50服务器快照：M5 SSD traceA30.12%；M5 H3 traceA0.43%；M7 H3 traceA18.33%、thinking5.24%；M8 H3 traceA35.00%、thinking17.40%；M7 SSD traceA1.03%、coder0.75%。本机稍后快照M5 SSD/H3 thinking15.62%/15.65%。百分比为输出token比例，不是现实工作量比例。
新增16项接续配置保留原B200、模型精度/TPDP、KV/state/权重账本、fabric、节点4QPS、prefixoff及四完整trace/input/output。M6沿用已验证原生host cache/fabric优化；M7/M8 SSD沿用已验证TP8 host并行。M8 SSD128检查已完成并二次复核；M6两组检查通过后程序自动开正式项。不能把检查算完整正式结果。
保留所有原计算进程和输出，自动保存完整细粒度流。已经消除本机/服务器M5 H3后续任务重复owner。本机继续thinking；服务器负责traceA/coder/traceB。
当前资源调度有另一个同项目会话参与；SMT线程不等于额外物理核。新增并发不再作为无条件提速，后续主要减少原生KV/LRU热循环及Python重复工作。此前M8代码优化的14%–16%收益仅来自有限对照，不能承诺全部模型或完整trace都同样提速。
完整队列/配置/源码bundle/native与校验收据已保存本机和实验室盘。weipa仍拒绝连接，旧partial保留，不进行部分结果拼接。
