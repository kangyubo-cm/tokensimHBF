# tokensimHBF 工作约定

这是用户授权保存到GitHub的私有研究仓库。保持private；没有明确授权，不得改为公开、启用公开Pages或把材料转发到其他仓库。

- 每轮先读本文件、README.md、validation/realhw/CURRENT_ACCEPTANCE.md和DELIVERY_VERIFICATION.md。原WSL环境接续时还必须翻阅HBFidea/AGENTS.md及其指定的原Claude session；私有会话和凭据不入库。
- 核心优先级是通用性、推理细节和科研可信度。不要按A6000型号、trace名称或目标误差添加专用拟合分支。
- 当前正式测量包为vllm_runtime_v6，主实验为validation/realhw/sim/diverse_ragged_20260924。名称带final的早期目录不代表当前正式结果。
- 区分功能正确性、复现一致性和真机精度；当前主实验均值36/40、全指标136/160在5%内。不能把严格失败改写为通过，不能删除真实断流、拒绝候选或未知环境信息。
- 当前完整端到端验证覆盖Qwen3-8B/A6000/vLLM本地KV；不能将其精度外推成所有模型、HBF实体或所有通信机制的保证。
- 只对受影响部分做必要验证。既有完整测试277项、工具测试26项、main对照8组已有记录；纯整理不要无原因反复跑GPU实验。
- 大文件在同一私有仓库的Release，artifacts/large-files.json说明每个文件及校验值。restore_artifacts.py只恢复缺失的大文件，不覆盖代码；原始完整包身份另见artifacts/full-bundle.SHA256SUMS。
- 新实验写新的输出目录；保存原始输入、配置、测量与环境。没有授权不更改服务器驱动、功率或时钟。
- 不更改HBFstudy；原开发工作树仍有未提交合并，本仓库是独立整理副本，不通过reset/clean等手段修改原树。
- 用户已在2026-09-24明确授权本次GitHub私有仓库创建、提交、推送和完整实验附件上传，覆盖此前交接记录中的“不提交/不推送”。不得把该旧限制当作本次阻塞项。

## 已授权的新架构实验（2026-09-24）
先读research/campaigns/hbf_arch_v1/CONTROL.md与PLAN.md。首轮prefix-off，后续prefix-on必须做。按session所有权、主会话双重审查、唯一远端队列管理；不能把旧发布验收与新实验混合。

## 当前研究阶段（2026-09-27）
第二阶段交付与放行状态以research/hbf_micro_v2/REPORT.md、STATE.md和manifest32.json为准。旧128/512队列停止且不恢复；新正式32格未放行、未执行。HBFSim仅作为已阅读参考。CPU性能诊断已结束，推荐32单线程worker但没有启动正式调度。结果与参数假设不可混作真实HBF校准；任何未来运行需保持精确代码/表/profile/trace绑定。

## 最新授权覆盖（2026-09-27，优先于上述第二阶段暂不放行）
原P1 M1–M4×A2/A3×四完整trace32，经8smoke通过后立即自动运行；其后M5/M6追加16。禁止related-work机制、粗GC critical path、旧128/512恢复。详细规则见根AGENTS第44节，当前代码/状态见research/campaigns/hbf_p1_static_v1/STATE.md，唯一服务器hbf-static-p1.service，32单线程。

## 最新范围调整：取消M2（2026-09-27）
用户取消M2八项并要求用后续实验补位。当前有效正式范围40：M1/M3/M4/M5/M6×A2/A3×四trace。原24worker保持，M5/M6提前补位，最大并发32。原manifest保持，queue_override.json排除M2并合并正式队列；详见根AGENTS45及当前STATE。

## 最新追加：A1 SSD对照20项（2026-09-27）
用户授权M1/M3/M4/M5/M6×A1×四trace20项加入自动队列，当前有效60，原40优先，M2仍取消，最大32worker。冻结A1原配置；新增manifest与case独立版本，运行中的40使用旧科学代码不热改。详见根AGENTS46和当前STATE。

## 最新资源与主机分工（2026-09-27）
服务器44并发：原32＋M1/M3/M4 SSD12。本机仅承接原HBF M5/M6 A2/A3 coder/thinking8，最多4核affinity0,2,4,6，按实际RAM限制补位；SSD M5/M6另8留服务器。原case/commit/trace字节身份保持，结果自动回传主队列复核；详见根AGENTS47，不能恢复旧server32或把两组8混淆。

## 最新服务器上限48（2026-09-27）
用户新增4个server worker运行M5 SSD四trace，原44保持。local原HBF8/4核分工不变，SSD M6四项等待。总60，科学版本不变，资源底线不变；按成熟worker峰值RSS+25%占位释放未使用预留。详见根AGENTS48。

## 最新优先级（2026-09-27）
用户全部M1/M3首要。服务器48worker保留，M1/M3共24项使用20物理核心池，其余24项使用6物理核心池；自动回收空闲优先核心，科学版本和本机任务不变。controller e5a2a17。实测SMT和Python访存循环均有开销，详细证据在diagnostics/cpu_priority_20260927；不得把短段1.67/1.74×当整trace保证。

## 最新M1/M3原生CPU版本（2026-09-27）
用户已明确要求实施，科学优化76ad286已验证并替代22个低进度case；旧partial保留，2个A2-thinking续跑原版，其他任务不动，总60不变。新case绑定native二进制/源码hash，绝不混合旧新输出。controller20c2163支持版本排除及成熟RSS自动占位；最新依据根AGENTS50与STATE。

## 最新CPU候选与项目对照（2026-09-27）
见根AGENTS51及当前STATE。新service-packet候选默认关闭、未部署，只测得1.07–1.27x核心CPU收益；DP分区仅完成小例诊断（实际墙钟1.79/1.24x），不是正式分区队列。不能借此再次自动重启冻结case。大幅执行器重写方案仍待实现。正式60及原进程不变。

## 最新硬约束与编译执行器（2026-09-28）
用户明确所有重要细粒度访存必须保留。compiled_waves_v3默认关闭，已通过本机32完整请求配对（M1A2墙钟1.576x、M3A3 1.111x）；不是全trace/服务器保证，未部署。曾发现并修复候选KV多dirty victim错误并行，失败留档。仅可加busy观察值容许0.1ns浮点舍入，其余严格对照。根AGENTS52、STATE与v3报告为当前入口，不再建议删除关键细节。
