# Modeling extensions: models, hardware systems, serving runtime

What this branch adds to TokenSim `main` so that new model families and new
hardware systems can be described in data, not code. HBF-specific material
(offload tier, paper presets) is in [hbf.md](hbf.md).

## 1. Models

### 1.1 Layer structure

A model is a stack of layers; each layer is a **token mixer** followed by an
**FFN**, and either may be absent:

| field (model YAML) | values | default |
| --- | --- | --- |
| `layer_types` | `full_attention`, `sliding_attention`, `linear_attention`, `none` per layer | all `full_attention` (all `sliding_attention` if `sliding_window` > 0) |
| `ffn_types` | `dense`, `moe`, `none` per layer | `moe` on the MoE layout's layers, `dense` elsewhere |
| `sliding_window` | window of `sliding_attention` layers | 0 |
| `linear_attention` | geometry of the linear-attention layers (below) | none |
| `attn_output_gate` | q_proj also emits an output gate (Qwen3-Next, Qwen3.5) | false |
| `moe.moe_layers` | explicit MoE layer indices | derived from `first_k_dense_replace` / `moe_layer_freq` |

This covers dense and MoE transformers, GQA/MQA/MLA attention, alternating
sliding/full attention (GPT-OSS, Gemma 3), hybrid linear attention (Qwen3-Next
and Qwen3.5 with Gated DeltaNet, Kimi-Linear with KDA, MiniMax-M1 with
lightning attention) and one-block-per-layer hybrids (Nemotron-H: `M` = Mamba2
mixer without FFN, `*` = attention without FFN, `-` = FFN only).

### 1.2 Linear attention

```yaml
linear_attention:
  kind: gdn            # gdn | kda | mamba2 | lightning | generic
  num_k_heads: 16      # query/key heads (Mamba2: n_groups)
  head_k_dim: 128      # state rows per value head (Mamba2: d_state)
  num_v_heads: 32      # value heads, one state matrix each (Mamba2: nheads)
  head_v_dim: 128      # state columns (Mamba2: head_dim)
  conv_kernel: 4       # short causal conv (0 = none)
  state_dtype: fp32
  chunk_size: 64       # chunk of the prefill scan
  prefix_caching: false
```

Linear-attention layers are fundamentally different from softmax attention and
are modeled as such:

* **Memory.** Each request holds `num_v_heads x head_k_dim x head_v_dim` state
  elements (plus `conv_channels x (conv_kernel - 1)` conv state) per layer, fixed
  in size, sharded over TP by value heads. It is charged against the same paged
  pool as the KV cache when the request is admitted (vLLM's hybrid allocator),
  so hybrids trade per-token KV for a per-request constant. Only full-attention
  layers grow the KV cache per token; sliding-window layers grow up to the
  window and are charged per request as well.
* **Prefix caching.** A cached prefix cannot restore a recurrent state unless
  the serving stack snapshots states at block boundaries; prefix hits are
  therefore ignored for models with linear layers unless
  `linear_attention.prefix_caching: true`.
* **Compute.** Prefill runs a chunked scan: per token and value head
  `4 dk dv` (inter-chunk state terms) + `2 C (dk + dv)` (intra-chunk
  attention), per key head `2 C dk` (WY/UT transform), plus the conv; state
  materialized once per chunk. Decode is a recurrent update: `6 dk dv` flops
  and one read + write of the state per sequence, independent of context
  length. Projections follow each kind (GDN `in_proj_qkvz` + `in_proj_ba`, KDA
  q/k/v/beta plus low-rank gates, Mamba2 z/x/B/C/dt, lightning q/k/v/gate),
  then a gated output norm and `out_proj`.
* **Latency source.** Linear-attention cores are priced by the analytical
  model (table name `linear_attention`, reported as missing so a collection
  run can fill it; AIConfigurator has `gdn` / `kda` / `mamba2` collectors).

### 1.3 Adding a model

`scripts/hf_config_to_model_yaml.py <config.json> --model-id ID --out data/models/ID.yaml`
reads the HF spellings of all of the above (`layer_types`,
`full_attention_interval`, `sliding_window_pattern`, `linear_attn_config`,
`attn_type_list`, `hybrid_override_pattern`, `linear_*`, `mamba_*`, MLA and
MoE fields, fp8 / int4 / mxfp4 quantization) and writes what it simplified
under `notes`. Catalog entries: 24 top-level YAML files, including Qwen3 (dense), Llama-3.1,
DeepSeek-V3.2 / Kimi-K2.7 / GLM-5.2 (MLA MoE), MiniMax-M2.7, Qwen3-Next-80B,
Qwen3.5-35B-A3B, Kimi-Linear-48B, GPT-OSS-20B, Gemma-3-12B, Nemotron-Nano-9B-v2,
MiniMax-M1; parameter counts match the published totals within 3%
(`tests/test_hybrid_models.py`, `tests/test_mla_models.py`). Parameter-count agreement is not a latency-accuracy bound.

## 2. Hardware systems

### 2.1 Devices

A device YAML gives per-dtype peak compute, memory, links and analytical
efficiencies, every number with a source and evidence grade. `base_device:`
(or `hardware_overrides:` in a cluster worker group) derives a variant; a
variant without tables reuses its base device's measured tables, rescaled by
`analytical(variant) / analytical(base)`. See [hbf.md](hbf.md#1-accelerators-derived-devices).

### 2.2 Memory tiers and how they are attached

```yaml
memory_tiers:
  hbf:
    kind: hbf
    capacity_bytes: {value: 5.5e11, source_id: my-assumption, grade: D}
    bandwidth_bytes_per_s: {value: 1.0e12, source_id: my-assumption, grade: D}
    access_latency_us: 5        # media latency, added once per operator reading the tier
    attach:
      link: pcie5_x16           # link class it sits behind; omit for on-package
      links: 2                  # parallel links
      shared_by: 8              # devices sharing the tier (capacity and bandwidth split)
placement: {weights: hbf}       # or kv_cache: hbf; unlisted classes stay in device memory
```

The effective bandwidth a device sees is `min(media, link x links) / shared_by`
and its share of capacity `capacity / shared_by`. The analytical model moves
weight bytes at the weight tier's bandwidth, KV/state bytes at the KV tier's
and activations at device-memory bandwidth, and adds each tier's access
latency; capacity accounting charges weights and KV to their tiers. Topologies
(`data/topologies/*.yaml`) describe the device interconnect as levels
(chip / node / rack / cluster) with a fabric (`switched`, `all_to_all`, `ring`,
`fat_tree`, `bus`), endpoints per level, oversubscription and collective
algorithm; `data/topologies/links.yaml` holds the link classes. These are
meant to be written per study: add a link class, a topology or a tier rather
than editing code.

## 3. Serving runtime

Latency outside the forward pass, all zero by default:

| option | meaning |
| --- | --- |
| `--admission_delay_ms` | arrival until the scheduler sees the request (API server, IPC) |
| `--admission_lag_steps` | steps a request arriving at a busy worker skips; `1` models vLLM V1 asynchronous scheduling (join step N+2) |
| `--output_delay_ms` | token produced until the client sees it (detokenize, stream); added to TTFT and E2E, not to TPOT |
| `--decode_attention_grouping ragged` | one attention kernel for a heterogeneous decode batch |
| `--kv_allocation_mode eager / scheduled` | full-prompt reservation or per-step KV allocation; scheduled mode currently supports local KV only |
| device `step_overhead_us` | per-step fixed cost (scheduling, launch) |

## 4. Finer-grained outputs

* `--export_requests`: per-request arrival, TTFT, TPOT, E2E, cached tokens,
  prefill chunks, recomputations.
* `--export_steps`: one row per step and worker: start time, latency, running /
  waiting / preempted counts, KV blocks used, prefill and decode tokens, mean/CV/maximum
  and individual decode context lengths, time per component (GEMM, attention, elementwise, MoE,
  LM head, communication, overhead) and per token-mixer type, FLOPs, weight /
  KV-and-state / activation bytes and collective payload bytes.
* In every result: `operator_work_totals` (FLOPs and bytes by class),
  `memory_traffic_bytes` (bytes served by each memory tier of each device),
  `operator_mixer_seconds`, `hardware_devices` (resolved device parameters and
  rank-0 memory accounting, including per-request linear state).

## 5. Accuracy boundaries

Follow [validation.md](validation.md) for matched configurations, sample integrity,
per-scenario 5% checks and latency CDFs. Hardware-specific measured data belongs
in named packages/configurations. The generic runtime does not embed the
experimental A6000 shape predictor. `simulation_config` in every result records
the actual scheduler and serving settings.
