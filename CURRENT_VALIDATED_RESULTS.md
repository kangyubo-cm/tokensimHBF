# 当前已复核的正式结果

此入口只列完整且复核、上传通过的正确执行版本；历史错误placement、smoke、partial与失败不计成功。

主矩阵目标48项，追加26项，总74项。当前确认并上传13项主矩阵完整结果。其余仍在执行或排队，不能把本页理解为项目全部完成。

|模型|架构|trace|实际执行版本|完整请求|数据入口|
|---|---|---|---|---:|---|
|M4|A1|coder|241ae4eca611|43011|[完整数据](https://github.com/kangyubo-cm/tokensimHBF/releases/tag/results-m4-corrected-2026-10-03-241ae4)|
|M4|A1|thinking|241ae4eca611|10812|[完整数据](https://github.com/kangyubo-cm/tokensimHBF/releases/tag/results-m4-corrected-2026-10-03-241ae4)|
|M4|A1|traceA|241ae4eca611|43058|[完整数据](https://github.com/kangyubo-cm/tokensimHBF/releases/tag/results-m4-corrected-2026-10-03-241ae4)|
|M4|A1|traceB|241ae4eca611|172800|[完整数据](https://github.com/kangyubo-cm/tokensimHBF/releases/tag/results-m4-corrected-2026-10-03-241ae4)|
|M4|A3|coder|241ae4eca611|43011|[完整数据](https://github.com/kangyubo-cm/tokensimHBF/releases/tag/results-m4-corrected-2026-10-03-241ae4)|
|M4|A3|thinking|241ae4eca611|10812|[完整数据](https://github.com/kangyubo-cm/tokensimHBF/releases/tag/results-m4-corrected-2026-10-03-241ae4)|
|M4|A3|traceA|241ae4eca611|43058|[完整数据](https://github.com/kangyubo-cm/tokensimHBF/releases/tag/results-m4-corrected-2026-10-03-241ae4)|
|M4|A3|traceB|241ae4eca611|172800|[完整数据](https://github.com/kangyubo-cm/tokensimHBF/releases/tag/results-m4-corrected-2026-10-03-241ae4)|
|M1|A3|thinking|6b764a00e6fc|10812|[完整数据](https://github.com/kangyubo-cm/tokensimHBF/releases/tag/results-validated-formal-2026-10-03)|
|M3|A1|thinking|241ae4eca611|10812|[完整数据](https://github.com/kangyubo-cm/tokensimHBF/releases/tag/results-validated-formal-2026-10-03)|
|M3|A3|thinking|241ae4eca611|10812|[完整数据](https://github.com/kangyubo-cm/tokensimHBF/releases/tag/results-validated-formal-2026-10-03)|
|M3|A1|traceA|241ae4eca611|43058|[完整数据](https://github.com/kangyubo-cm/tokensimHBF/releases/tag/results-validated-formal-2026-10-03)|
|M1|A1|thinking|6b764a00e6fc|10812|[完整数据](https://github.com/kangyubo-cm/tokensimHBF/releases/tag/results-m1-a1-thinking-6b764a0-f082cfd1)|

M4推荐下载 `tokensimHBF-m4-complete-reproduction-original-v2.tar.gz`：包含原执行Git对象241ae4、8项原配置、完整输入和可迁移重放入口。8项数据包保持原版本，所有细粒度流与DP分片保留。[M4原执行代码](https://github.com/kangyubo-cm/tokensimHBF/tree/results/source-m4-original-executed-241ae4)。

自动归档在服务器完成检查后执行，电脑开机联网时自动转存、核验并上传private GitHub；离线期间服务器继续保存归档，电脑恢复后补传。GitHub凭据保留在电脑。
