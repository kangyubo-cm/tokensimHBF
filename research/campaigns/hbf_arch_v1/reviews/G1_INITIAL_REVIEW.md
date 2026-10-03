# 主会话：G1首轮结构与合同复核

结论：接受初次缺项审计作为开发依据；尚未放行正式实验，G1完整配置冻结尚待最终profile与128-case manifest。

## 已独立核实
直接读取本地官方源配置与构造代码，未只依赖session1摘要：
- Qwen35：40层/10 full/30 GDN，2 KV heads、256 head_dim、TP2。每rank KV=10×1×256×2×2=10240 B/token；矩阵状态=30×16×128×128×4=31457280 B/request。
- Qwen397：60层/15 full/45 GDN，2 KV heads、TP8发生复制，每rank KV=15360 B/token；64 value heads按TP8分片，矩阵态23592960 B/request。
- GDN2：gdn2_1.3B构造gdn2_per_layer=1；Block调用GatedDeltaNet2(hidden_size=2304)，实际算子默认16状态头、128维、expand_v=1，不使用可选softmax配置n_head=18。18层矩阵态18874368 B/request；历史KV为0。
- Kimi Linear源配置为20 KDA＋7 full MLA；V4/V4.1具不同压缩/候选配置，不能代用V3.2。已核实这类结构缺项存在；尚未复核它们未来的实现成本和完整驻留账本。

## 具体问题与下发动作
1. session2 draft schema使用要求64位的_sha校验Git commit，本仓库40位SHA-1会被误拒。已用实际管理commit构造有效case复现，证据G1_SCHEMA_REPRO.json；要求区分Git身份与SHA256并补针对性测试。
2. manifest级需要独立校验128笛卡尔组合、唯一性、48/48/32、同fabric内容、四原trace实际N/总tokens及计划一致性；布尔自报字段不是证据。
3. session1须区分semantic support与operator evidence。没有B200/H100实测表不是唯一否决理由；可用明确来源的分析路径并声明范围。未知/缺失结构不能通过代理模型隐藏。
4. embedding是否复制必须按所选vocab-parallel实现定义，不能一律计每rank完整embedding。
5. 先完成事件hook的小提交，推进共享有限缓冲路径和M1/M4可运行切面，再扩展M2/M3与ds；允许已验收case分批执行，但正式放行仍绑定确切commit/profile/manifest，未完成模型仍保留清单。

session1/session2继续实施，下一次复核等待它们交付发生变化的代码/profile/schema，不重复检查本次未变化的源配置。
