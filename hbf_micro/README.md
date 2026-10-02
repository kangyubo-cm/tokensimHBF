# hbf_micro：HBF × Hybrid Attention 分层研究基础 v0.1

当前第二阶段新增policy、service table、系统接入与性能结果见[第二阶段报告](../research/hbf_micro_v2/REPORT.md)。本页后文保留第一阶段v0.1的基础说明与当时边界。

本轮交付是**独立、可运行的小规模器件原型＋分层实验设计**。它不替换tokensimHBF，不是完整NAND产品模型，不宣称复现FlashAccel/HBFlex，也没有启动正式大实验。阅读与代码审计基线为本项目`9f937b9517d8f877f84d4bf3210dc4fc350b29f0`，不是上游TokenSim的hbf分支。

## 交付导航

1. [现有能力与缺口审计、模块边界](docs/AUDIT_AND_ARCHITECTURE.md)
2. [MemoryOp / HBFMicroResult接口与计费边界](docs/INTERFACES.md)
3. [Phase A：HBF device anatomy微实验清单](docs/PHASE_A.md)
4. [Phase B：Kimi K3 / Qwen3.8 primitive trace](docs/PHASE_B.md)
5. [参数、来源、假设及待定项](docs/PARAMETERS_AND_SOURCES.md)
6. [第一批物理不变量测试](tests/test_foundation.py)
7. [机器可读参数](profiles/reference_parameters.json)、[模型事实](profiles/model_facts.json)、[PDF版本与哈希](profiles/sources.json)

## 运行最小检查

仅Python标准库，无TokenSim、CUDA、模型权重或第三方Python包依赖。在WSL仓库根目录：

```bash
cd /home/kyb/HBFidea/manager/code
python3 -m unittest discover -s hbf_micro/tests -v
python3 -m hbf_micro --output outputs/hbf_micro/toy_gc.json
```

示例仅有两次写入与一个小GC周期，`tErase=1ms`是单元测试假设。初始镜像预置、外部路径理想化、测试中显式设定的零register-copy时延均明确标注，不能拿示例时间作为HBF硬件预测。

## 本轮实现边界

| 已实现 | 边界 |
| --- | --- |
| page/block/plane/die/stack显式地址与容量 | 不逐cell或晶体管仿真；按需分配页元数据 |
| read/program/erase，plane或die忙域 | 固定时延参考；程序不可抢占；partial-program/ISPP未建模 |
| per-plane page register与read cache register | 有限占用、输出背压、可关闭流水；cache-program命令未建模 |
| TSV/base/PHY/package的排队路径 | 速率和时延必须显式配置；不假定所有链路为UCIe |
| 每die或base-die外围资源组织 | 并行资源数是独立研究参数；不从位置推导性能或面积 |
| logical-object映射、out-of-place更新、RMW | naïve对象局部或跨plane条带；subpage packing/coalescing未建模 |
| 显式有效页搬迁、块擦除、GC与wear计数 | **阻塞式greedy参考GC**；非HBFlex后台/生命周期GC |
| 写粒度放大、GC WAF、总WAF、逐block erase count | 原始整数保留；寿命天数、retention、ECC、坏块、热效应未建模 |
| KDA/GDN、MLA、QSA语义流量原语与handoff | 参数化fixture，不是完整Kimi K3/Qwen3.8 checkpoint或真实kernel访存 |

未知服务参数用`None`，调用未配置的erase等服务会拒绝执行。结果中`not_modeled`与“已建模但本次没有发生（0）”不同。每个replay默认最多10,000个MemoryOp、20,000个物理命令；长trace应使用系统层service model，而不是直接灌入本原型。

FlashAccel/HBFlex的完整baseline仍是明确列出的后续实现项。当前`plane_striped`只是通用条带参考，不能在图中重命名为“已复现FlashAccel”；当前blocking GC也不能重命名为HBFlex reclamation。

## 本轮验证证据

33项本机测试通过，覆盖N·tR、plane并行、program/read互斥、buffer背压、共享链路、块擦除、GC字节/wear守恒、逻辑映射、QSA与handoff。详见[验证摘要](../research/hbf_micro_v1/evidence/verification.json)、[完整测试输出](../research/hbf_micro_v1/evidence/unit_tests.txt)、[小型GC原始结果](../research/hbf_micro_v1/evidence/toy_gc.json)。它们证明这些不变量和接口行为，不证明真实HBF器件或完整Kimi/Qwen性能精度。

GC示例仅2次host整页更新：8KiB host写，12KiB有效页GC搬迁，20KiB物理program，1次block erase，WAF=2.5；这些是显式toy条件下的算术检查，不是论文预测结果。没有运行正式Phase A/B矩阵。
