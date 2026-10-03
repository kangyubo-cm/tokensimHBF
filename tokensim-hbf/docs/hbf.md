# HBF and memory-hierarchy studies

This branch keeps everything in TokenSim `main` and adds what is needed to
study accelerator-memory and KV-offload hierarchies such as High-Bandwidth
Flash (HBF). Nothing in the simulator is tied to one paper's experiments: the
hardware points of the HBF characterization study (arXiv:2608.11668) are
shipped as data (an example device, an example cluster, a config generator
with presets), not as code paths.

| Topic | Where |
| --- | --- |
| Build an accelerator variant | `data/devices/*.yaml` with `base_device`, or `hardware_overrides` in a cluster worker group |
| KV offload tiers (SSD, HBF) | `data/kv_transfer/mooncake_store_hbf.json`, `mooncake_store_ssd_capacity_matched.json` |
| Paired HBF/SSD configs for any cluster | `scripts/hbf/make_configs.py` |
| Models | `data/models/*.yaml`; add one with `scripts/hf_config_to_model_yaml.py` |
| Traces | `qwen-bailian-usagetraces-anon` submodule, `--workload_type qwen_jsonl` |

## 1. Accelerators: derived devices

A derived device is a catalog device with some fields replaced. Everything not
listed is inherited, except identity (`device_id`, `display_name`, `aliases`).

As a catalog entry (`data/devices/h100_sxm_hbm3e_48g.yaml`):

```yaml
schema_version: 1
device_id: h100_sxm_hbm3e_48g
base_device: h100_sxm
sources:
  hbf-paper-assumption: {grade: D, reference: https://arxiv.org/abs/2608.11668}
memory:
  kind: hbm3e
  capacity_bytes: {value: 51539607552, source_id: hbf-paper-assumption, grade: D}
  bandwidth_bytes_per_s: {value: 1.5e12, source_id: hbf-paper-assumption, grade: D}
```

Inline in a cluster (`data/clusters/8_h100/tp8_gddr7_32g.json`), convenient for
sweeps because no YAML is needed per point:

```json
{"role": "hybrid", "hardware": "h100_sxm", "num_workers": 8, "network": "netw1",
 "hardware_overrides": {"memory": {"kind": "gddr7",
                                   "capacity_bytes": 34359738368,
                                   "bandwidth_bytes_per_s": 1.792e12}}}
```

Inline variants get the id `<base>+<hash of the overrides>`. Bare numbers in
overrides are recorded with `source_id: override`, grade D. Any field of the
device schema can be overridden (`peak_compute`, `interconnect`,
`analytical`, `memory.reserved_bytes`, ...); `family` cannot change.

**Latency of a derived device.** When the variant has no operator tables of
its own, the `operator_table` backend looks each operator up in the tables of
the nearest ancestor that has them (lookup, interpolation and extrapolation
all happen on the measured device) and multiplies the result by

```text
analytical(operator, variant) / analytical(operator, measured device)
```

using the uncalibrated roofline of the device family. A capacity-only variant
therefore reproduces the base device exactly; a bandwidth variant slows
memory-bound operators (decode GEMMs, decode attention) and leaves
compute-bound ones (long prefill GEMMs) almost unchanged. Measured collective
tables are kept only while the interconnect (`scale_up_link`,
`scale_up_ports`, `host_link`) is unchanged. Results record the table device
(`latency_backends.<device>.table_device_id`) and how many shapes were
rescaled (`operator_variant_scaled_counts`); `hardware_devices` in every
result holds the resolved parameters of each device, its base and overrides,
plus rank-0 memory accounting (KV bytes per token, KV blocks, weight bytes).

Compare variants against their base with the same backend. With
`--latency_backend analytical` every device (base and variant) is priced by
the formulas alone, which is the consistent choice for devices far from any
measured part.

### Memory tiers inside a device

A device can hold more than one kind of memory, e.g. HBF stacks next to HBM
on the package, or LPDDR behind a chip-to-chip link. `memory:` stays the
primary tier; `memory_tiers:` adds named tiers and `placement:` puts weights
and/or the KV cache into them (unlisted classes stay in the primary tier):

```yaml
# inline in a cluster worker group, or in a device YAML with base_device
hardware_overrides:
  memory_tiers:
    hbf: {kind: hbf, capacity_bytes: 549755813888, bandwidth_bytes_per_s: 1.0e12}
  placement: {weights: hbf}          # kv_cache stays in HBM
```

Effects: the analytical model moves weight bytes at the weight tier's
bandwidth, KV bytes at the KV tier's and activations at device memory
bandwidth, so a weights-in-HBF variant slows weight-streaming GEMMs but not
attention (and a KV-in-HBF variant the reverse); on measured tables this
enters through the variant ratio of section 1. Capacity follows placement:
weights are charged to their tier (the run fails if they do not fit) and the
KV cache gets whatever its tier has left. `hardware_devices.<id>` in the
result reports `memory_tiers`, `placement` and, under `rank0_memory`,
`weight_tier`, `kv_tier` and `kv_capacity_bytes`. Bare numbers in overrides
are recorded with `source_id: override`, grade D.

## 2. KV offload tiers

The Mooncake Store (`MooncakeStoreConnector`, see [mooncake.md](mooncake.md))
has an optional offload tier behind its DRAM tier: `offload_tier: "ssd"` or
`"hbf"`. Both share admission, LRU eviction, blocking writes and the load/save
schedule of vLLM's `MooncakeStoreConnector`; they differ only in the media
model.

| Field | SSD | HBF |
| --- | --- | --- |
| capacity | `ssd_capacity_gb` / `ssd_capacity_blocks` | `hbf_capacity_gb` / `hbf_capacity_blocks` |
| bandwidth (GB/s) | `ssd_read_bw_gbps`, `ssd_write_bw_gbps` | `hbf_seq_read_bw_gbps`, `hbf_seq_write_bw_gbps`, `hbf_random_4k_read_bw_gbps`, `hbf_random_4k_write_bw_gbps` (default 0.8 x sequential) |
| latency (us) | `ssd_read_latency_us`, `ssd_write_latency_us` | `hbf_read_latency_us`, `hbf_write_latency_us` |

HBF bandwidth for an I/O of `b` bytes is the 4 KiB random bandwidth up to
4 KiB, the sequential bandwidth from 10 MiB, and log-interpolated in between.
An I/O costs `latency + bytes / bandwidth`.

Loads from the offload tier to an accelerator also cross the store's transfer
engine. By default SSD loads use `nvmeof` and HBF loads use the store
`protocol` (e.g. `rdma`, 50 GB/s unless `protocol_bandwidth_gbps` says
otherwise), so an HBF tier faster than the network is capped by the network.
Set `offload_protocol` (e.g. `"nvlink"`) and `protocol_bandwidth_gbps` when
the HBF sits closer to the accelerator.

Setting `memory_capacity_blocks: 1` (as the example configs do) removes the
store's DRAM tier so every offloaded block lives on the tier under test.
Metrics: `mooncake_{ssd,hbf}_{read,write}_{blocks,bytes}`,
`mooncake_hbf_tier_hit_count`, `mooncake_disk_tier_hit_count` and
`mooncake_disk_hit_tokens` (all offload tiers), `mooncake_offload_profiles`
(the tier parameters, and `experiment_label` if set).

`scripts/hbf/make_configs.py --cluster <cluster.json> --preset HBF1 --out DIR`
writes `cluster.json` (memory replaced through `hardware_overrides`),
`hbf.json` and a capacity-matched `ssd.json`. Presets exist for `h100_sxm` and
`b200_sxm` (`HBF1`, `HBF1-48GiB`, `HBF2`); every value can be overridden
(`--memory-gib`, `--memory-tbs`, `--offload-gib`, `--hbf-gbps`, ...).

## 3. Models

`data/models/*.yaml` is the single source of model architecture; PSLA files
(`data/psla/*.json`) only carry workload defaults and SLOs.

| model_id | attention | KV bytes / token | weights |
| --- | --- | --- | --- |
| qwen3-4b | GQA 32/8, head_dim 128 | 144 KiB | bf16 |
| qwen3-32b | GQA 64/8, head_dim 128 | 256 KiB | bf16 |
| llama-3.1-405b | GQA 128/8 | 504 KiB | bf16 |
| deepseek-v3.2 | MLA (512 + 64) | 68.6 KiB | fp8 block |
| glm-5.2 | MLA (512 + 64) | 87.8 KiB | bf16 |
| kimi-k2.7 | MLA (512 + 64) | 68.6 KiB | int4 weight-only (experts) |
| minimax-m2.7 | GQA 48/8, head_dim 128 | 248 KiB | fp8 block |

**MLA.** `kv_lora_rank > 0` makes a model MLA: the KV cache holds one latent
of `kv_lora_rank + qk_rope_head_dim` elements per token and layer, replicated
on every TP rank. Projections follow vLLM's MLA layer (q_a/kv_a replicated,
q_b/kv_b/o_proj split by heads); prefill attention is priced as regular
attention over decompressed K/V, decode attention as one latent "head" read
once for K and V.

**Adding a model.**

```bash
python scripts/hf_config_to_model_yaml.py path/to/config.json \
    --model-id my-model --alias My-Model --out data/models/my-model.yaml
```

The converter lists what it simplified under `notes` (DeepSeek sparse
attention, MTP layers, mixed-precision checkpoints, mixed layer types). Then
copy any `data/psla/*.json`, set `"model": "my-model"`, and pass it with
`--model`.

## 4. Trace replay

`--workload_type qwen_jsonl --dataset_path <trace>` replays a JSONL trace with
its timestamps (`--trace_timestamp_scale` or `--trace_target_qps` rescale
them; `--request_count` and `--dataset_skip_count` select a slice). The
Qwen Bailian traces carry prefix hashes for 16-token blocks, so replay them
with `--block_size 16`. The same trace runs unchanged against any model and
cluster; only `--model` and `--cluster` change.

**Per-request output.** `--export_requests` writes `requests_<qps>.jsonl`
next to the result: arrival time, prompt/output length, TTFT, TPOT, E2E,
cached prompt tokens, prefill chunks and recomputations of every request, in
the same units vLLM's benchmark clients report.

**Decode attention grouping.** By default the backend prices a decode batch
with one table lookup per context bucket (`--decode_context_bucket`, 128
tokens) and sums them, so every distinct bucket pays a kernel's fixed cost.
For a trace-driven batch whose contexts spread over many buckets this
multiplies decode-attention time (5-11x per layer for 8-64 requests of
`traceA` on H100). `--decode_attention_grouping ragged` prices the whole
decode batch as one kernel at the mean context, which keeps the total KV
traffic and pays the fixed cost once, like vLLM's single ragged-batch kernel.
The default stays `bucketed` so results match `main`.

## 5. Validation

`../validation/` (next to the checkout in the HBFidea workspace) holds the
harness; each step below is a command there.

1. **Unit tests** — `python -m unittest discover -s tests` (all of `main`'s
   tests plus HBF tier, derived-device, MLA and grouping tests).
2. **Parity with `main`** — `run_cases.py <main checkout> golden/main main`,
   `run_cases.py <this checkout> runs/x main`, then
   `compare.py golden/main runs/x --ignore-added`: eight fixed-seed cases
   (synthetic, JSON pairs, prefix reuse, Mooncake SSD, MoE, and 300-request
   traceA replays on H100/B200) must be field-for-field identical; only new
   output fields may appear.
3. **Parity with the original HBF snapshot** — `run_cases.py <hbf snapshot>
   golden/hbf hbf`, `run_cases.py <this checkout> runs/generic_hbf
   generic_hbf`, `hbf_alignment.py`: the offload schedule (store hits, puts,
   blocks written, prefix hits) must match exactly; byte counters must scale
   by exactly the corrected KV bytes per token; latency changes with the
   latency model and is reported, not asserted.
4. **Physical invariants** (in the unit tests): KV bytes per token equal the
   Hugging Face formula, parameter counts match published sizes, a
   capacity-only variant reproduces its base, halving memory bandwidth slows
   small-batch decode by 1.6-2x and a 4k-token prefill by under 15%.
5. **Ground truth** — the workspace realhw harness compares matched requests,
   throughput, latency percentiles/maxima and CDFs, records sample failures, and
   exposes a 5% pass/fail gate. See [validation.md](validation.md) and the current
   measured operating range. A6000 results do not validate every catalog device.

## 6. Known limitations

- DeepSeek sparse attention (V3.2, GLM-5.x indexers) is not modeled: attention
  reads the whole context and the indexer cache is not counted.
- One weight dtype per model: mixed-precision checkpoints (e.g. int4 routed
  experts with bf16 attention) are priced at the dominant dtype.
- A derived device far from its base (different compute *and* memory) leans
  on the analytical ratio; prefer `--latency_backend analytical` or measured
  tables for such points.
- The HBF tier models capacity, bandwidth and latency; it does not model
  flash internals (page/block granularity, write amplification, GC, endurance).
- Imported vLLM `fp8_block` GEMM rows have a large timing floor on some
  devices. The collector disables CUDA graphs on that path, so cross-framework
  differences alone do not establish corrupt data. Use tables matching the
  target framework/timing path; TensorRT-LLM data predicts TensorRT-LLM rather
  than proving vLLM accuracy.
- Historical HBF/SSD alignment cases had zero HBF read bytes: they validate
  matched scheduling and byte accounting, not HBF read-path latency accuracy.
