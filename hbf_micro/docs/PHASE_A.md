# Phase A：HBF device anatomy，先分层再组合

目标是回答“性能来自哪一层”，不比较未经匹配的整机数字，也不把FlashAccel/HBFlex方案当作新贡献。本轮只运行不变量测试；下表是后续微实验清单。

## 共同协议

固定同一份逻辑操作与依赖、字节数、到达时序、初始化/预热规则、映射seed和度量窗口。每对实验声明一个主因素及其必需的派生变化；保存配置diff。改变plane/die数量时给出固定总容量的对照，且单独记录随plane数增长的寄存器/外围资源成本，不能声称无面积代价。

每层先采用足够小的可手算fixture，再扩大到论文几何。报告issue/eligible/completion、每资源busy/wait、buffer峰值、逻辑/物理字节、plane load、GC搬迁与wear。队列等待之和不当作E2E；依赖等待、设备response与系统暴露stall分开。

## 匹配消融清单

| ID | 只改变的主因素 | 固定/派生控制 | 回答的科研问题 | 主要证据与状态 |
| --- | --- | --- | --- | --- |
| A00 | 操作/地址合法性 | 同一几何 | 模型是否遵守page program与block erase边界？ | double-program、block-only erase、缺参数拒绝；已测试 |
| A01 | READ/PROGRAM/ERASE primitive及页数 | 单plane、理想外部路径；tR/tPROG固定，tBERS明确假设 | 单元媒体成本是什么？N页是否约N·tR？ | 媒体时间与字节/erase计数；已测试，真实tBERS待来源 |
| A02 | 可并行plane数1→2→8→32 | 总页数固定，blocks/plane由容量等式派生；总外部带宽固定/先理想化 | 带宽增长来自plane并行还是接口？何时达瓶颈？ | 读组最大/平均plane load、layout wave ratio、实际array timeline；基础已测试 |
| A03 | page→cache register流水开关 | 同样page+cache两份容量；只关闭/开启array与输出重叠 | 收益来自额外容量还是双缓冲流水？ | 同缓冲预算的流水测试；已实现开关。cache register≠额外prefetch SRAM |
| A04 | die组织/忙域 | 总plane数和容量固定；per-plane vs保守die互斥分开 | 多die本身是否有收益，还是只解除die级限制？ | 独立planes与die-gate对照；已测试。真实命令限制待资料 |
| A05 | TSV/internal共享带宽 | 同一plane/die、页大小与PHY；扫描一个内部瓶颈 | 阵列并行能否转化成离栈吞吐？ | PathHop队列/字节/吞吐；已实现，不给TSV凭空设论文值 |
| A06 | R/W mix与program时机 | 总读写字节与布局相同，只平移program到来时刻 | read-wave被program占用与读到达模式放大多少？ | 同plane75µs program不可抢占；不同plane情况取决于忙域。已测试基础互扰 |
| A07 | 外围电路组织per_die↔base_die | **相同总外围lane预算**，不同时改变tR和路径带宽 | 位置变化、资源池化和内部传输各贡献多少？ | 先无额外路径时应可相同；再单独加已定义路径。标题TypeI/II歧义已规避 |
| A08 | base-die排队/缓冲或轻处理 | 先透传；资源预算固定，处理语义/输入输出字节另有合同 | 瓶颈在base die还是NAND？处理收益是否抵消开销？ | base路径已实现；**light preprocessing not_modeled**，需先绑定具体已有处理与参考实现，不发明免费计算 |
| A09 | package route | GPU、HBM/HBF容量、媒体几何与placement固定；先全HBF miss | direct、cascaded、co-located差异来自哪条共享路径？ | 路径模板已实现；HBM阵列/命中由系统层负责。cascaded不自动表示HBM数组中转 |
| A10 | 物理placement/scheduling baseline | 相同介质、buffer预算和语义trace | 大对象、细粒度KV、专家集合是否产生不同plane imbalance？ | naive vs通用striped已实现；完整FA/HBFlex-like按下节实现，未完成前不画其性能曲线 |
| A11 | invalid-page/lifetime混合与GC时机 | 同一host写入/失效序列、OP容量、映射；分别改packing或触发 | 有效页copy多少？WAF来自页粒度还是GC？ | 基础blocking greedy真实copy/erase已实现；后台/生命周期策略待实现 |
| A12 | 磨损分布/可选wear-leveling | 总host字节与GC规则先固定，生命周期分布事先定义 | 平均磨损是否掩盖少量热block？寿命由均值还是最坏块约束？ | erase histogram/max/std/CV含未使用块已实现；wear leveling及真实寿命not_modeled |

A07不能把“外围位于base die”直接解释为单一串行控制器，也不能把per-die版本免费增加lane数。A09的co-located路径在没有HBM流量时可能与direct相同，这应是结果，不能人为加入架构奖励/惩罚。

### 读波次的两种口径

布局不平衡`rho=max(L_i)/mean(L_i)`与`max(L_i)/ceil(sum(L_i)/P)`不相同，尤其在少于一个hyper-page的小访问时。v0.1报告后一种layout指标和完整array事件；含program/缓冲/链路干扰的observed read-wave计数仍需统一定义，不能由总latency/tR直接冒充。

## Baseline/reference实现规格，不作为创新

| Baseline | 必须包含的行为 | 当前状态 |
| --- | --- | --- |
| B0 naive | 对象局部/普通分配；即时完整page program；greedy reclaim；固定FIFO | 原型具备基础版本，研究参数明示 |
| B1 FlashAccel-like | 按执行顺序跨planes放权重；hyper-page/grouped KV读取；超载plane页搬到HBM；SRAM预取；新KV聚合写回；请求隔离block及相应容量浪费 | `plane_striped`仅包含条带这一部分；其余待实现。见FlashAccel§4–6、Fig6–12 |
| B2 HBFlex-like | PG内striping、prefix replica选择、热点SRAM offload、placement-aware work-tile排序；有限共享SRAM与prefill窗口writeback；root-start-time寿命标签、跨层packing、延后reclaim | 设计参考，未实现完整策略。见HBFlex§4–5 |

B1/B2比较先固定硬件资源，再比较policy；论文的整package面积预算对照另开一组，不能把容量/plane数和策略效果混在同一个消融。模型不输出plane，但器件scheduler可以基于自己维护的映射进行placement-aware调度。若系统需要按work tile重排，返回受约束的调度handle，不让模型硬编码plane。

## 寿命实验的合规口径

区分logical host writes、page rounding、RMW、GC copies、erase次数、热block分布。无P/E上限、retention/温度、坏块和长期写负载依据时不输出真实寿命天数。文献中的SLC约100K P/E是参考条件，不是当前HBF样片保证；HBFlex的约30×GC WAF是其特定实验结果，不能硬填进我们的模型。
