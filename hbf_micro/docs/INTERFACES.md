# MemoryOp与HBFMicroResult v0.1

## MemoryOp

实现见`interfaces.py`，JSON约束见`memory_op.schema.json`。单位固定：秒、字节、整数token边界。input stream按issue time排序，同时间保持稳定输入次序；显式依赖只能引用先前记录，便于流式检查。

| 字段 | 含义 |
| --- | --- |
| timestamp | 最早可提交时间；有依赖时并不保证立刻eligible |
| request_id,phase | 所属请求与prefill/decode/handoff等阶段 |
| layer_id,layer_type | 层身份与KDA/GDN/Gated-MLA/QSA/MoE类型，静态/控制项可用layer=-1 |
| object_type | weight/expert_weight/kv_cache/latent_cache/recurrent_state/convolution_state/indexer_cache/indexer_partial_state/activation等，不混记 |
| operation | read/write/discard/fence。**program和erase是器件内部命令，不由模型指定物理block** |
| logical_object_id | 张量/快照的稳定逻辑身份；shared expert、routed expert和private state分开 |
| offset,size | 对该逻辑对象的stored-byte范围；不预先4KiB补齐 |
| precision | 源张量的明确格式；量化scale可另列对象。不得用未知dtype冒充BF16 |
| priority | 保留提示；v0.1用FIFO参考，priority调度标not_modeled |
| op_id,depends_on | 唯一操作ID与数据依赖；不能只靠同一timestamp猜handoff顺序 |
| object_version,token_boundary | 可用版本与语义前缀边界，二者不必相等 |
| access_group_id | 一次attention/work-tile读组，供波次统计；不是物理plane选择 |
| metadata | logical layout、shard、来源、合成路由标记等；拒绝physical_plane/die/stack等物理地址提示 |

对象模型示例：`request/7/layer/2/kda/live_state`、`prefix/hashX/layer/2/state_snapshot/v3`、`model/rev/layer/5/routed/expert/17/weight`。只读snapshot和可修改running state必须不同身份；共享对象只有最后一个引用释放后才DISCARD。

`size`描述存储格式下的字节，包括明确的packed/scale布局。HBM/HBF placement由tokensimHBF选择，设备只处理实际发给HBF的子集；不能把所有primitive activation/state访问都默认送往NAND。

## 返回值与延迟口径

`HBFMicroResult`包含op_id/status、issued/eligible/completed时间、response_time、dependency_wait、逻辑字节、物理read/program字节、累计资源排队时间、未建模项。

- `response_time_s = completed_at_s - eligible_at_s`：服务模型回填的主要目标。
- `dependency_wait_s = eligible_at_s - timestamp`：上游依赖等待，与设备排队分开。
- `cumulative_queue_wait_s`是多个页/资源累计值，可能重叠，**不能与response相加，也不等于critical-path stall**。
- `exposed_gpu_stall_s=null`：需要tokensimHBF根据GPU计算/通信重叠求出。
- RunResult另含resource timeline、物理地址命令（仅器件侧输出）、按对象类别的流量、稀疏逐block erase count及含未磨损块的直方图。

v0.1返回`layout_read_wave_amplification = max_plane_pages / ceil(total_pages / plane_count)`，显式`access_group_id`跨多条MemoryOp合并为`group:<id>`；未指定时按op_id。它是给定读组的布局波次指标；不能拿它代替含program干扰、buffer背压、链路排队的实际总时延。真实调度read-wave计数尚未作为统一指标实现，明确not_modeled，原始array事件可供后续定义和核对。

## 写放大与守恒

```text
physical_program_bytes = host_page_program_bytes + gc_program_bytes
write_granularity_amp  = host_page_program_bytes / host_logical_write_bytes
gc_WAF                 = physical_program_bytes / host_page_program_bytes
total_WAF              = physical_program_bytes / host_logical_write_bytes
free_pages + valid_pages + invalid_pages = capacity_pages
```

分母为0时返回null；GC关闭时GC WAF与GC读写返回null而非假0。RMW读量、GC读量、foreground物理读量分别统计。erase字节不冒充program字节；wear随block erase增加。无PE/retention/温度/负载依据时，寿命天数始终null。

## 接回系统层的边界

先离线测`T=f(op,size,layout,plane load,R/W mix,queue; buffer occupancy,free-page fraction,GC state,geometry,path,warm state)`。仅op/size与平均带宽不足以描述GC和缓冲背压。

`backend.py`定义ServiceFeatures/HBFServiceModel，但没有伪造已拟合后端。后续表格必须携带配置/trace哈希、单位、来源、支持域与留出验证；域外明确拒绝或只回放一个有界窗口。

新emitter应在现有模型内存路径**选择stack/plane之前**生成语义操作；不要拿已经带plane_start的事件当新的模型接口。保留旧路径作legacy backend，通过单独开关选择新backend，避免大面积重构。

GPU计算、HBM阵列/放置、服务调度归tokensimHBF。NAND与器件内部资源归hbf_micro。H2F/PHY/GPU入口必须明确计费方和响应端点：如果微模型包含某跳，系统侧就不能再次收费。固定trace的open-loop replay不能自动预测改变HBF之后的dynamic batch；系统级结论必须经service model反馈重算调度。
