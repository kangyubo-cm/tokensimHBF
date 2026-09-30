#!/usr/bin/env python3
"""Measure decode rows batched into a prefill attention call and merge them as ``mixed_decode_attention``.

vLLM runs one attention call per layer over every sequence of a step. With
FlashAttention 2 (Ampere/Ada) a decode-only batch takes the decode layout: the
query heads of a KV group are packed into one tile, so each KV head is read
once (grid ``(1, batch, kv_heads)``). A step that also carries a prefill chunk
runs the varlen layout for all sequences (grid ``(ceil(max_q / 64), batch,
heads)``): every decode row is processed once per query head, re-reading its
KV head for each head of the group, and occupies ``max_q / 64`` query tiles.
Decode tokens in mixed steps therefore cost several times their decode-only
price. This script measures, with vLLM's own attention backend,

    extra(B, C, S) = t(B decode rows at context C + one S-token prompt) - t(the S-token prompt alone)

and stores it as ``latency_us`` of the ``mixed_decode_attention`` table (the two
raw timings are kept in ``mixed_us`` / ``prefill_us``). Backends that split a
mixed batch into separate prefill and decode kernels (FlashInfer, FA3 with
scheduler metadata) do not need the table: without it TokenSim prices decode
rows of mixed steps with the decode-only table.

    PYTHONPATH=tools/aiconfigurator python scripts/collect/collect_mixed_attention.py \
        --device rtx_a6000 --package data/operator_data/rtx_a6000/vllm \
        --num-heads 32 --num-kv-heads 8 --head-dim 128

Requires vLLM and an AIConfigurator checkout (its vLLM attention harness,
``collector/vllm/utils.py``) on ``PYTHONPATH``. KV blocks are placed at random
like AIConfigurator's attention collector; ``--block-size`` should match the
served engine (vLLM default 16).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
from pathlib import Path

from common import environment_record, time_kernel

from TokenSim.operator_data.generator import merge_packages  # noqa: E402
from TokenSim.operator_data.package import OperatorDataPackage, PackageMeta, SourceRecord  # noqa: E402


def ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x]


class AttentionHarness:
    """One vLLM attention call over given (seq_len, query_len) pairs, as AIConfigurator's collector builds it."""

    def __init__(self, heads: int, kv_heads: int, head_dim: int, block_size: int,
                 capture_max_seq_len: int | None = None, cuda_graph_sizes: tuple[int, ...] = ()):
        import torch
        from collector.vllm import utils as aic

        self.torch, self.aic = torch, aic
        self.heads, self.kv_heads, self.head_dim, self.block_size = heads, kv_heads, head_dim, block_size
        self.model_dir = os.path.join(os.path.dirname(aic.__file__), "fake_hf_model")
        self.backend_name = None
        self.capture_max_seq_len = capture_max_seq_len
        self.cuda_graph_sizes = tuple(sorted(cuda_graph_sizes))
        self.last_shape = {}

    def time_us(self, seq_lens: list[int], query_lens: list[int], iters: int) -> float:
        import contextlib

        torch, aic = self.torch, self.aic
        from vllm.config import set_current_vllm_config
        from vllm.platforms import current_platform
        from vllm.utils.import_utils import resolve_obj_by_qualname
        from vllm.v1.attention.backends.registry import AttentionBackendEnum
        from vllm.v1.attention.backends.utils import set_kv_cache_layout
        from vllm.v1.attention.selector import AttentionSelectorConfig

        dtype, device = torch.bfloat16, torch.device("cuda:0")
        seq_lens, query_lens = list(seq_lens), list(query_lens)
        active_batch = len(seq_lens)
        if self.capture_max_seq_len is not None and max(seq_lens) > self.capture_max_seq_len:
            raise ValueError("sequence exceeds the configured graph-capture context")
        if self.cuda_graph_sizes and all(q == 1 for q in query_lens):
            padded = next((n for n in self.cuda_graph_sizes if n >= active_batch), active_batch)
            seq_lens += [1] * (padded - active_batch)
            query_lens += [1] * (padded - active_batch)
        spec = aic.BatchSpec(seq_lens=seq_lens, query_lens=query_lens)
        config = aic.create_vllm_config(
            model_name=self.model_dir, max_model_len=self.capture_max_seq_len or max(seq_lens), block_size=self.block_size,
            num_gpu_blocks=8192, max_num_seqs=len(seq_lens), max_num_batched_tokens=max(8192, sum(query_lens)),
            head_dim=self.head_dim, num_heads=self.heads, num_kv_heads=self.kv_heads,
        )
        with contextlib.ExitStack() as stack:
            stack.enter_context(set_current_vllm_config(config))
            selector = AttentionSelectorConfig(
                head_size=self.head_dim, dtype=dtype, kv_cache_dtype="auto", block_size=self.block_size,
                use_mla=False, has_sink=False, use_sparse=False, use_mm_prefix=False,
            )
            backend_cls = resolve_obj_by_qualname(current_platform.get_attn_backend_cls(None, selector, num_heads=self.heads))
            self.backend_name = backend_cls.get_name()
            kv_spec = aic.create_standard_kv_cache_spec(config, False)
            blocks = 1 + sum(-(-s // self.block_size) for s in seq_lens)
            queries, keys, values, k_hist, v_hist = [], [], [], [], []
            for s_len, q_len in zip(seq_lens, query_lens):
                k_full = torch.randn(s_len, self.kv_heads, self.head_dim, dtype=dtype, device=device)
                v_full = torch.randn(s_len, self.kv_heads, self.head_dim, dtype=dtype, device=device)
                queries.append(torch.randn(q_len, self.heads, self.head_dim, dtype=dtype, device=device))
                keys.append(k_full[s_len - q_len :])
                values.append(v_full[s_len - q_len :])
                k_hist.append(k_full[: s_len - q_len])
                v_hist.append(v_full[: s_len - q_len])
            query, key, value = torch.cat(queries), torch.cat(keys), torch.cat(values)
            metadata = aic.create_common_attn_metadata(spec, self.block_size, device)
            kv_cache, history_slots = aic.create_kv_cache_and_block_mappings(
                block_size=self.block_size, num_kv_heads=self.kv_heads, head_size=self.head_dim,
                dtype=kv_spec.dtype, device=device, num_blocks=blocks, common_attn_metadata=metadata,
                randomize_blocks=True,
            )
            kv_cache = kv_cache.transpose(0, 1).contiguous()
            set_kv_cache_layout(backend_cls.get_required_kv_cache_layout())
            stack.callback(set_kv_cache_layout, None)
            order = backend_cls.get_kv_cache_stride_order()
            if order != tuple(range(kv_cache.ndim)):
                inverse = [order.index(i) for i in range(kv_cache.ndim)]
                kv_cache = kv_cache.permute(*order).contiguous().permute(*inverse)
            # Full decode graphs keep the captured scalar maximum and pad the
            # batch with empty sequences. Their split-KV launch can differ from
            # capturing a standalone call at the current batch/context.
            if self.capture_max_seq_len is not None and all(q == 1 for q in query_lens):
                metadata.max_seq_len = self.capture_max_seq_len
            if active_batch < len(seq_lens):
                metadata.seq_lens[active_batch:] = 0
                metadata.seq_lens_cpu_upper_bound[active_batch:] = 0
                metadata._seq_lens_cpu[active_batch:] = 0
                metadata._num_computed_tokens_cpu[active_batch:] = 0
                metadata.slot_mapping[active_batch:] = -1
            builder_cls, impl_cls = aic.get_attention_backend(AttentionBackendEnum[self.backend_name])
            builder = builder_cls(kv_spec, ["placeholder"], config, device)
            attn_metadata = builder.build(common_prefix_len=0, common_attn_metadata=metadata)
            impl = impl_cls(num_heads=self.heads, head_size=self.head_dim, scale=self.head_dim**-0.5,
                            num_kv_heads=self.kv_heads, alibi_slopes=None, sliding_window=None, kv_cache_dtype="auto")
            layer = aic.MockAttentionLayer(device)
            if history_slots.numel() > 0:
                impl.do_kv_cache_update(layer, torch.cat(k_hist), torch.cat(v_hist), kv_cache, history_slots)
            output = torch.empty_like(query)
            self.last_shape = {"active_batch": active_batch, "padded_batch": len(seq_lens),
                               "capture_max_seq_len": metadata.max_seq_len,
                               "backend": self.backend_name,
                               "flash_attention_version": getattr(impl, "vllm_flash_attn_version", None)}

            def run():
                if not backend_cls.forward_includes_kv_cache_update:
                    impl.do_kv_cache_update(layer, key, value, kv_cache, metadata.slot_mapping)
                impl.forward(layer, query, key, value, kv_cache, attn_metadata, output=output)

            try:
                return time_kernel(run, iters=iters, cuda_graph=True, repeat=5)
            except RuntimeError:
                if self.capture_max_seq_len is not None:
                    raise  # Explicit serving capture measurements must not silently change protocol.
                return time_kernel(run, iters=iters)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", required=True, help="TokenSim device_id")
    parser.add_argument("--package", required=True, help="operator package directory to merge into")
    parser.add_argument("--backend", default="vllm", help="backend label of the package")
    parser.add_argument("--num-heads", type=int, required=True, help="query heads per rank")
    parser.add_argument("--num-kv-heads", type=int, required=True, help="KV heads per rank")
    parser.add_argument("--head-dim", type=int, required=True)
    parser.add_argument("--decode-batches", default="1,2,4,8,16,32,64,128,256")
    parser.add_argument("--contexts", default="128,512,1024,2048,4096,8192")
    parser.add_argument("--prefill-tokens", default="64,256,1024,2048,4096,8192")
    parser.add_argument("--max-kv-tokens", type=int, default=1_100_000, help="skip cases holding more cached tokens")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--operator", default="")
    args = parser.parse_args()

    harness = AttentionHarness(args.num_heads, args.num_kv_heads, args.head_dim, args.block_size)
    env = environment_record()
    source_id = f"measured:{args.device}:mixed_decode_attention:{args.backend}"
    common = {"attn_dtype": "bf16", "kv_cache_dtype": "bf16", "num_heads": args.num_heads,
              "num_kv_heads": args.num_kv_heads, "head_dim": args.head_dim, "window_size": 0}
    prefill_only = {s: harness.time_us([s], [s], args.iters) for s in ints(args.prefill_tokens)}
    rows = []
    for s, prefill_us in prefill_only.items():
        for c in ints(args.contexts):
            for b in ints(args.decode_batches):
                if b * c > args.max_kv_tokens:
                    continue
                mixed_us = harness.time_us([c + 1] * b + [s], [1] * b + [s], args.iters)
                rows.append({**common, "decode_batch": b, "context_len": c + 1, "prefill_tokens": s,
                             "latency_us": max(0.0, mixed_us - prefill_us), "mixed_us": mixed_us,
                             "prefill_us": prefill_us, "kernel": f"vllm-{harness.backend_name}", "source_id": source_id})
                print(f"B={b:4d} C={c:5d} S={s:5d} mixed {mixed_us:9.1f} us prefill {prefill_us:8.1f} us", flush=True)
    source = SourceRecord(
        source_id=source_id, grade="A", method="measured",
        reference="scripts/collect/collect_mixed_attention.py",
        notes=(f"{env['device_name']}; torch {env['torch']} cuda {env['cuda']}; vLLM {harness.backend_name} backend; "
               f"block size {args.block_size}, randomized blocks; CUDA-graph replay of 5 calls, median of "
               f"{args.iters}; latency = mixed call - prefill-only call; collected {_dt.date.today().isoformat()} "
               f"by {args.operator or 'unknown'}"),
        device=args.device, backend=args.backend,
    )
    meta = PackageMeta(dataset_version=f"{args.device}-{args.backend}-mixed-attention-{_dt.date.today().isoformat()}",
                       device_id=args.device, backend=args.backend, sources={source_id: source},
                       notes="Mixed-step decode attention measured with scripts/collect/collect_mixed_attention.py.")
    package = OperatorDataPackage.from_rows(meta, {"mixed_decode_attention": rows})
    target = Path(args.package)
    if (target / "generation_meta.yaml").is_file():
        package = merge_packages(OperatorDataPackage.load(target), package, prefer="extra")
    package.write(target)
    print(f"wrote {len(rows)} mixed_decode_attention rows into {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
