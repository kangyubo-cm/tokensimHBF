#!/usr/bin/env python3

import argparse
import json
import simpy
from pathlib import Path
import os
import time

from util.results import export_result, print_all_stats
from util.request import get_requests, LLMSource
from util.tqdm import TqdmManager
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import g_time, reset_g_time, Request
from TokenSim.llm.llm_scheduler import DEFAULT_MAX_NUM_BATCHED_TOKENS
from TokenSim.config.config import ClusterConfig, KVTransferConfig, ParallelConfig
from TokenSim.config.parallel_config import EXPERT_PARALLEL_SCOPES
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.config.serving import ServingOverheads
from TokenSim.errors import ConfigurationError, SimulationStateError
from TokenSim.hardware import HardwareContext
from TokenSim.latency import FALLBACK_POLICIES


def check_results(
    args: argparse.Namespace,
    requests: list[Request],
    engine: LLMEngine,
    model_config: PSLAConfig,
    cluster: ClusterConfig,
    duration: float,
    request_count: int,
    prefill_lens: list[int],
    decode_lens: list[int],
    simulator_wall_time: float,
):
    notdone = [r.id for r in requests if not r.is_done]
    if notdone:
        failed_path = Path.cwd() / "results"
        failed_path.mkdir(parents=True, exist_ok=True)

        failed = "Failed " + args.cluster + "_" + str(args.qps) + ": " + str(notdone)
        with open(failed_path / "failed.txt", "a", newline="\n") as file:
            file.write(failed + "\n")

        if args.results_path == "":
            diagnostic_path = failed_path
        else:
            diagnostic_path = Path(args.results_path)
        diagnostic_path.mkdir(parents=True, exist_ok=True)
        snapshot = {
            "failure": "simpy_event_queue_exhausted_with_unfinished_requests",
            "cluster": args.cluster,
            "qps": args.qps,
            "simulation_time": duration,
            "simulator_wall_time": simulator_wall_time,
            "unfinished_requests": [
                {
                    "id": req.id,
                    "status": req.status.name,
                    "generation_idx": req.generation_idx,
                    "decode_len": req.decode_len,
                    "needs_recompute": req.needs_recompute,
                    "recompute_tokens": req.recompute_tokens,
                }
                for req in requests
                if not req.is_done
            ],
            "workers": [
                {
                    "id": worker.id,
                    "role": worker.role,
                    "status": worker.status.name,
                    "running": [req.id for req in worker.scheduler.running],
                    "waiting": [req.id for req in worker.scheduler.waiting],
                    "gpu_blocks": (
                        worker.scheduler.block_manager.get_gpu_status()
                        if hasattr(worker.scheduler, "block_manager")
                        else None
                    ),
                }
                for worker in engine.workers
            ],
        }
        failure_file = diagnostic_path / f"failure_{args.qps}.json"
        temporary_file = failure_file.with_suffix(".json.tmp")
        temporary_file.write_text(json.dumps(snapshot, indent=4) + "\n")
        os.replace(temporary_file, failure_file)
        raise SimulationStateError(
            f"simulation ended with {len(notdone)} unfinished requests; "
            f"diagnostics written to {failure_file}"
        )

    print_all_stats(g_time, requests, engine, duration, request_count, prefill_lens)
    export_result(
        args=args,
        g_time=g_time,
        engine=engine,
        model_config=model_config,
        cluster=cluster,
        request_count=request_count,
        prefill_lens=prefill_lens,
        decode_lens=decode_lens,
        requests=requests,
        notdone=notdone,
        duration=duration,
        simulator_wall_time=simulator_wall_time,
    )


def parse_cuda_graph_sizes(value: str) -> tuple[int, ...]:
    from TokenSim.latency.operator_table import VLLM_CUDA_GRAPH_SIZES

    if not value:
        return ()
    if value.strip().lower() == "vllm":
        return VLLM_CUDA_GRAPH_SIZES
    return tuple(int(v) for v in value.split(",") if v.strip())


def main(args: argparse.Namespace, campaign_event_sink=None):
    reset_g_time()
    latency_backend_type = get_latency_backend_type(args.latency_backend)
    hardware = HardwareContext.load(args.data_root)

    cluster = ClusterConfig.from_file(args.cluster)
    kv_transfer_override = (
        KVTransferConfig.from_file(args.kv_transfer_config)
        if args.kv_transfer_config
        else None
    )
    kv_transfer_config = cluster.effective_kv_transfer(kv_transfer_override)
    model_config = PSLAConfig.from_file(args.model_config_path).from_args(args)
    parallel_config = build_parallel_config(args, cluster, model_config)
    validate_moe_parallel_config(model_config, parallel_config)

    tqdm_manager = TqdmManager(verbose=args.verbose, program_id=args.program_id)
    env = simpy.Environment()
    requests, prefill_lens, decode_lens = get_requests(
        args=args,
        model_config=model_config,
        block_size=args.block_size,
        tqdm_submit_func=lambda req_num: tqdm_manager.update(req_num),
    )

    request_count = len(requests)
    tqdm_manager.set_total(request_count)

    engine = LLMEngine(
        env=env,
        block_size=args.block_size,
        batching=args.batching,
        kv_transfer_config=kv_transfer_config,
        psla_config=model_config,
        cluster_config=cluster,
        parallel_config=parallel_config,
        hardware=hardware,
        prefill_worker_pool_type=args.prefill_worker_pool_type,
        decode_worker_pool_type=args.decode_worker_pool_type,
        max_parallem_sum=args.max_parallem_sum,
        max_occupy_ratio=args.max_occupy_ratio,
        latency_backend_type=latency_backend_type,
        latency_fallback=args.latency_fallback,
        operator_backend=args.operator_backend,
        decode_context_bucket=args.decode_context_bucket,
        decode_attention_grouping=args.decode_attention_grouping,
        cuda_graph_sizes=parse_cuda_graph_sizes(args.cuda_graph_sizes),
        random_seed=args.random_seed,
        debug_print=getattr(args, "debug_print", False),
        max_num_batched_tokens=max_num_batched_tokens(args),
        kv_allocation_mode=args.kv_allocation_mode,
        prefix_cache_enabled={"auto": None, "off": False, "on": True}[
            getattr(args, "prefix_cache", "auto")
        ],
        dp_affinity_policy=getattr(args, "dp_affinity_policy", "round_robin"),
        memory_system_profile_path=getattr(args, "memory_system_profile", None),
        hbf_service_profile=getattr(args, "hbf_service_profile", None),
        effective_max_context_tokens=getattr(args, "effective_max_context_tokens", None),
    )
    engine.export_steps = bool(getattr(args, "export_steps", False))
    host_rank_executor=None
    if os.environ.get("TOKENSIM_M5_HOST_TP_RANKS","0")=="1":
        from TokenSim.hardware.rank_processes import RankProcesses
        dp_rank=int(os.environ["TOKENSIM_HOST_DP_REPLICA"])
        cpus=[int(v) for v in os.environ["TOKENSIM_HOST_EXECUTOR_CPUS"].split(",")]
        if os.environ.get("TOKENSIM_M5_HOST_PRIVATE_TEMPLATES","0")=="1":
            import copy
            shared=engine.idle_wave_template_pool
            if shared is not None:
                for worker in engine.workers:
                    fabric=worker.memory_system.fabric
                    private=copy.copy(shared)
                    private._items=shared._items.copy()
                    private._structure_ids=shared._structure_ids.copy()
                    fabric._shared_idle_template_pool=private
                # A template pool is host memoization, never a GPU resource.
                # Each rank still executes the unchanged finite timing model.
                engine.idle_wave_template_pool=None
        host_rank_executor=RankProcesses(engine,ranks=[w.global_rank for w in engine.workers if w.dp_rank==dp_rank],cpus=cpus)

    if latency_backend_type == "hbf_service":
        engine.retain_step_log = False
    if campaign_event_sink is not None:
        engine.set_campaign_event_sink(campaign_event_sink)
    engine.serving = ServingOverheads(
        admission_delay_s=args.admission_delay_ms / 1e3,
        admission_lag_steps=args.admission_lag_steps,
        output_delay_s=args.output_delay_ms / 1e3,
        output_delay_per_running_s=args.output_delay_per_running_us / 1e6,
    )
    engine.validate_request_capacity(requests)

    source = LLMSource(
        env=env,
        engine=engine,
        requests=requests,
        qps=args.qps,
        distribution=model_config.distribution,
    )

    env.process(source)

    wall_start = time.perf_counter()
    engine.start_debug_clock(wall_start)
    if args.sim_time is not None:
        env.run(args.sim_time)
    else:
        env.run()
    engine.raise_if_failed()
    simulator_wall_time = time.perf_counter() - wall_start

    duration = env.now

    check_results(
        args,
        requests,
        engine,
        model_config,
        cluster,
        duration,
        request_count,
        prefill_lens,
        decode_lens,
        simulator_wall_time,
    )
    if host_rank_executor is not None:host_rank_executor.close()



LATENCY_BACKEND_KEYWORDS = ("operator_table", "analytical", "hbf_service")


def max_num_batched_tokens(args: argparse.Namespace) -> int | None:
    """Per-step token budget of the paged-attention scheduler; ``None`` disables chunking."""
    if not getattr(args, "chunked_prefill", True):
        return None
    return int(getattr(args, "max_num_batched_tokens", DEFAULT_MAX_NUM_BATCHED_TOKENS))


def get_latency_backend_type(latency_backend: str) -> str:
    """Map the CLI value to a backend type."""
    if latency_backend in LATENCY_BACKEND_KEYWORDS:
        return latency_backend
    raise ConfigurationError(
        f"unsupported latency backend {latency_backend!r}; "
        "use 'operator_table' (tables with analytical fallback) or 'analytical'"
    )


def build_parallel_config(
    args: argparse.Namespace,
    cluster: ClusterConfig,
    model_config: PSLAConfig,
) -> ParallelConfig:
    base = cluster.effective_parallel_config(
        model_parallel_config=model_config.parallel_config
    )
    return base.override(
        tensor_parallel_size=getattr(args, "tensor_parallel_size", None),
        pipeline_parallel_size=getattr(args, "pipeline_parallel_size", None),
        data_parallel_size=getattr(args, "data_parallel_size", None),
        data_parallel_rank=getattr(args, "data_parallel_rank", None),
        data_parallel_size_local=getattr(args, "data_parallel_size_local", None),
        enable_expert_parallel=getattr(args, "enable_expert_parallel", None),
        expert_parallel_scope=getattr(args, "expert_parallel_scope", None),
        expert_parallel_size=getattr(args, "expert_parallel_size", None),
        expert_placement_strategy=getattr(args, "expert_placement_strategy", None),
        all2all_backend=getattr(args, "all2all_backend", None),
    )


def validate_moe_parallel_config(
    model_config: PSLAConfig,
    parallel_config: ParallelConfig,
) -> None:
    if parallel_config.enable_expert_parallel and not model_config.moe_config.enabled:
        raise ConfigurationError("enable_expert_parallel requires a MoE model config")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()

    parser.add_argument("--sim_time", type=float, default=None)

    parser.add_argument("--qps", type=float, required=True)
    parser.add_argument(
        "--batching", choices=["static", "dynamic", "paged-attn"], default="dynamic"
    )
    parser.add_argument(
        "--distribution", choices=["burst", "uniform", "poisson"], default="uniform"
    )
    parser.add_argument("--request_count", type=int, default=100)
    parser.add_argument("--prefill_mean_len", type=int)
    parser.add_argument("--prefill_range_len", type=int)
    parser.add_argument("--decode_mean_len", type=int)
    parser.add_argument("--decode_range_len", type=int)
    parser.add_argument(
        "--decode_len_distribution",
        choices=["uniform", "exponential", "capped_exponential", "burst"],
        default="uniform",
    )

    parser.add_argument("--block_size", type=int, default=16)
    parser.add_argument(
        "--model",
        dest="model_config_path",
        type=str,
        default="./data/psla/llama-7b.json",
    )
    parser.add_argument("--cluster", type=str, default="./data/clusters/1_a100/h1.json")
    parser.add_argument("--kv_transfer_config", type=str, default=None)
    parser.add_argument(
        "--prefill_worker_pool_type",
        choices=["round_robin", "least_gpu_memory", "balanced_load"],
        default="round_robin",
    )
    parser.add_argument(
        "--decode_worker_pool_type",
        choices=["round_robin", "least_gpu_memory", "balanced_load"],
        default="least_gpu_memory",
    )
    parser.add_argument("--max_parallem_sum", type=int, default=99999)
    parser.add_argument("--max_occupy_ratio", type=float, default=1.0)
    parser.add_argument(
        "--kv_allocation_mode", choices=["eager", "scheduled"], default="eager",
        help="Reserve the full prompt at admission (eager) or only scheduled KV chunks (scheduled).",
    )
    parser.add_argument(
        "--max_num_batched_tokens",
        type=int,
        default=DEFAULT_MAX_NUM_BATCHED_TOKENS,
        help=(
            "Token budget of one paged-attn step (vLLM V1 chunked prefill): decodes are "
            "served first, prompts longer than the remaining budget are prefilled in chunks."
        ),
    )
    parser.add_argument(
        "--chunked_prefill",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable to prefill every prompt in a single step regardless of length.",
    )
    parser.add_argument("--tensor_parallel_size", type=int, default=None)
    parser.add_argument("--pipeline_parallel_size", type=int, default=None)
    parser.add_argument("--data_parallel_size", type=int, default=None)
    parser.add_argument("--data_parallel_rank", type=int, default=None)
    parser.add_argument("--data_parallel_size_local", type=int, default=None)
    parser.add_argument(
        "--enable_expert_parallel",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--expert_parallel_scope",
        choices=list(EXPERT_PARALLEL_SCOPES),
        default=None,
        help="Which ranks share one copy of the experts: every TP x DP rank (global) or one DP replica (per_dp).",
    )
    parser.add_argument(
        "--expert_parallel_size",
        type=int,
        default=None,
        help="Ranks per expert-parallel group; validated against the TP/DP layout and the scope.",
    )
    parser.add_argument(
        "--expert_placement_strategy",
        choices=["linear", "round_robin"],
        default=None,
    )
    parser.add_argument(
        "--all2all_backend",
        choices=[
            "allgather_reducescatter",
            "naive",
            "deepep_high_throughput",
            "deepep_low_latency",
        ],
        default=None,
    )
    parser.add_argument(
        "--moe_routing_distribution",
        choices=["uniform", "skew", "hot", "burst"],
        default=None,
    )
    parser.add_argument("--moe_hot_experts", type=str, default=None)
    parser.add_argument("--moe_hot_expert_fraction", type=float, default=None)

    parser.add_argument(
        "--verbose", type=str, choices=["none", "simple", "tqdm"], default="tqdm"
    )
    parser.add_argument(
        "--debug-print",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--program_id", type=int, default=0)
    parser.add_argument("--results_path", type=str, default="")
    parser.add_argument(
        "--output_delay_per_running_us",
        type=float,
        default=0.0,
        help="Serving overhead: extra output delay per request running in the step that produced the token.",
    )
    parser.add_argument(
        "--cuda_graph_sizes",
        default="",
        help=(
            "Comma-separated CUDA-graph token sizes, or 'vllm' for vLLM V1's defaults; a step's "
            "GEMM/elementwise/collective work is padded to the next size (default: no padding)."
        ),
    )
    parser.add_argument(
        "--admission_delay_ms",
        type=float,
        default=0.0,
        help="Serving overhead: arrival -> visible to the scheduler (API server, IPC).",
    )
    parser.add_argument(
        "--admission_lag_steps",
        type=int,
        default=0,
        help="Step boundaries a request arriving at a busy worker waits (1 = vLLM V1 async scheduling).",
    )
    parser.add_argument(
        "--output_delay_ms",
        type=float,
        default=0.0,
        help="Serving overhead: token produced -> seen by the client (added to TTFT and E2E).",
    )
    parser.add_argument(
        "--export_steps",
        action="store_true",
        help=(
            "Also write steps_<qps>.jsonl: one row per scheduler step and worker with batch "
            "composition, component times, KV occupancy, FLOPs and bytes moved."
        ),
    )
    parser.add_argument(
        "--export_requests",
        action="store_true",
        help="Also write requests_<qps>.jsonl with per-request arrival, TTFT, TPOT and E2E.",
    )
    parser.add_argument(
        "--prefix_cache", choices=["auto", "off", "on"], default="auto",
        help="Cross-request prefix cache. 'off' is the first HBF campaign setting.",
    )
    parser.add_argument(
        "--dp_affinity_policy", choices=["round_robin", "stable_hash"], default="round_robin",
        help="DP dispatch; stable_hash uses session_root_id, then chat_id, then request ID.",
    )
    parser.add_argument("--hbf_service_profile", type=str, default=None, help="Source-bound fast HBF table/profile; mutually exclusive with old memory path")
    parser.add_argument(
        "--memory_system_profile", type=str, default=None,
        help="Optional finite HBF memory-system profile; capability-gated research execution.",
    )
    parser.add_argument(
        "--effective_max_context_tokens", type=int, default=None,
        help="Optional workload admission limit for input plus full output tokens.",
    )
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--dataset_skip_count", type=int, default=0)
    parser.add_argument(
        "--trace_timestamp_scale",
        type=float,
        default=None,
        help="Scale loaded timestamped trace arrivals as new_ts = old_ts * scale.",
    )
    parser.add_argument(
        "--trace_target_qps",
        type=float,
        default=None,
        help=(
            "Scale timestamped trace arrivals to this QPS using "
            "scale = original_trace_qps / trace_target_qps."
        ),
    )
    parser.add_argument(
        "--workload_type",
        choices=["synthetic", "json_pairs", "qwen_jsonl"],
        default="synthetic",
    )
    parser.add_argument("--random_seed", type=int, default=0)

    parser.add_argument(
        "--latency_backend",
        type=str,
        default="operator_table",
        help=(
            "'operator_table' (per-operator tables with analytical fallback) "
            "or 'analytical' (formulas only)."
        ),
    )
    parser.add_argument(
        "--latency_fallback",
        choices=list(FALLBACK_POLICIES),
        default="table_first",
        help="How operator_table handles shapes missing from the tables.",
    )
    parser.add_argument(
        "--operator_backend",
        type=str,
        default=None,
        help="Operator-data backend to load for every worker (e.g. trtllm, vllm, analytical).",
    )
    parser.add_argument(
        "--decode_context_bucket",
        type=int,
        default=128,
        help="Decode attention lookups round context length up to this multiple.",
    )
    parser.add_argument(
        "--decode_attention_grouping",
        choices=("bucketed", "ragged"),
        default="bucketed",
        help=(
            "bucketed: sum context buckets; ragged: one lookup at the batch's exact mean context."
        ),
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="./data",
        help="Directory holding devices/, topologies/, models/ and operator_data/.",
    )

    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()

    if args.distribution == "burst":
        args.qps = float("inf")
    main(args)
