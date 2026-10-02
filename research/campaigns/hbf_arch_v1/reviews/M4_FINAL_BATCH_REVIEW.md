# M4最终整批复核

已集成77107b9/904f5fd/e80163d/36a3cd3/e98f0f6。一次集中检查81项通过，约3秒墙钟；此前不变的269681条trace逐行审计和基础证据复用。getter冲突保留等价的manager写法，未放宽测试。

关键问题已解决：八HBF stack波次并行但入口共享；长prefill采用token tile穿过全部层并按bin读取embedding，38656 B/token工作区有明确生命周期，无隐藏跨bin activation；head预算从层预算剥离、近端读与head计算只取max一次；新状态仍零历史KV且真实占容量；Groq直接GPU首导入后加载family的顺序错误修复。

CPU加速限定资源排空且同ready、无显式bank映射时精确重放相对调度/聚合计数；忙碌/不适用路径保留详细调度。旋转plane cursor、busy fallback、字节与延迟等价已检验。内核执行、合成embedding访问、无下一层预取、GC和HBF组件能耗缺参等边界明示，不宣称HBF真机校准。

本实现接受冻结M4:A2/A3科学配置。下一步是一次最终服务器candidate/绑定与结果有效性联调，主会话签确切manifest+commit后运行，不再因非必要字段或其他模型未完成拖住首批。prefix-on和其余模型未取消。
