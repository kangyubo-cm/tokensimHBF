# M4 A2/A3集中复核（用户要求提速后）

已读77107b9与904f5fd的实际路径、profile、ledger、事件及测试。8-stack权重波次现并行且受共同GPU入口约束，A3缓存拟合场景暖decode不重读整模型，零KV和独立FP32 state保留。无下一层预取、当前层先取数再计算、合成embedding行访问等均为显式研究假设，不冒充真机实现。

一次批量73项检查出现2个旧DebugWorkerStub兼容错误；主会话直接将可选memory_system读取改getattr，并只复跑受影响3个debug测试通过，不再往返小补丁。初始失败收据保留。

实测非正式CPU probe input32/output16：A2 wall11.627s、模拟本体10.769s；A3 wall1.423s、模拟本体0.666s（含cold fill）。这证明需要消除重复页调度开销，不能直接据小fixture启动极慢的全trace。session1已有e801向量化约4.7倍加速，继续精确复用资源排空时的重复wave模板；忙碌情况走参考路径，验证delay/bytes等价，不改变物理参数。

尚需修复的实质容量项：layer-major的内部token bins需要保留跨bin hidden activation；当前workspace只有当下tile，embedding却提前读整批，缺少持久batch buffer。要求单列全batch hidden buffer和tile临时workspace（或合法token-major流水并收费），再更新tile大小及容量检查。不能用未记账主机/外存掩盖。

附加指标暂缺明确null/not_modeled、不用于比较，不阻塞主线。其他模型、SSD对照或额外防护不阻塞M4已就绪子集。正式approval仍等待上述关键容量和执行成本条件。
