from __future__ import annotations
import os

from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import Any, Callable, Optional
import logging
import json
import math
import time
from pathlib import Path

import simpy

from TokenSim.config.config import (
    CacheConfig,
    ClusterConfig,
    KVTransferConfig,
    ParallelConfig,
    ParallelRankInfo,
    WorkerConfig,
    _GB,
)
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.errors import ConfigurationError, SimulationStateError
from TokenSim.kv_transfer import (
    ConnectorStats,
    KVConnectorFactory,
    KVConnectorMetadata,
    P2PConnector,
)
from TokenSim.config.serving import ServingOverheads
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import HbfSramMemorySystem, MemorySystemProfile
from TokenSim.hardware.memory_fabric import IdleWaveTemplatePool
from TokenSim.hardware.hbm_resident import HBMResidentMemorySystem, HBMResidentProfile
from TokenSim.hardware.hybrid_moe_memory import HybridMoeMemorySystem
from TokenSim.hardware.dense_attention_memory import DenseAttentionMemorySystem
from TokenSim.hardware.mla_moe_memory import MLAMoeMemorySystem
from TokenSim.moe.routing import StepRouteHistogramCache, StepRouteTable
from TokenSim.hardware.sparse_moe_memory import SparseMoeMemorySystem
from TokenSim.hardware.ced_engram_memory import CEDEngramMemorySystem
from TokenSim.hardware.placement import build_topology_placement
from TokenSim.hardware.topology import TopologyPlacement
from TokenSim.latency import build_latency_backend, effective_fallback
from TokenSim.latency.operator_table import collective_model_for
from TokenSim.operator_data.coverage import MissingShapeReport
from TokenSim.llm.llm_request import Request, RequestStatus
from TokenSim.llm.llm_scheduler import (
    DEFAULT_MAX_NUM_BATCHED_TOKENS,
    LLMDynamicScheduler,
    LLMPagedAttnScheduler,
    LLMStaticScheduler,
)
from TokenSim.placement import (
    BalancedLoadWorkerPool,
    DataParallelWorkerPool,
    LeastGpuMemoryWorkerPool,
    RoundRobinWorkerPool,
)
from TokenSim.parallel import ParallelCommunicator
from TokenSim.moe import MoEModelConfig, ExpertPlacement, build_expert_placement
from TokenSim.config.model_config import ModelSpec


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class Task(Enum):
    ADD = auto()
    STEP = auto()
    STOP = auto()


@dataclass
class Message:
    task: Task
    sender_id: int = 0
    requests: list[Request] | None = None
    metadata: Any | None = None

    def __lt__(self, other: Message):
        return self.task.value < other.task.value


class WorkerStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    STOPPED = auto()


class RequestCompletionDebugPrinter:
    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        self.wall_start: float | None = None

    def start(self, wall_start: float | None = None) -> None:
        self.wall_start = time.perf_counter() if wall_start is None else wall_start

    def record(self, event: str, request: Request, timestamp: float) -> None:
        if not self.enabled or self.wall_start is None:
            return
        wall_elapsed = time.perf_counter() - self.wall_start
        print(
            f"[request={request.id}] debug event={event} "
            f"wall_elapsed_s={wall_elapsed:.6f} "
            f"request_id={request.id} input_len={request.prefill_len} "
            f"output_len={request.generation_idx} timestamp={timestamp:.6f}"
        )


class Worker:
    def __init__(self, env: simpy.Environment, id: int) -> None:
        self.env = env
        self.id = id
        self.msg_queue = simpy.PriorityStore(self.env)

    def send_task(
        self,
        worker: Worker,
        task: Task,
        requests: Optional[list[Request]] = None,
        metadata=None,
    ):
        worker.msg_queue.put(Message(task, self.id, requests, metadata))

    def check(self, requests: list[Request]):
        logger.debug(
            "worker %s check at time=%s requests=%s",
            self.id,
            self.env.now,
            _request_ids(requests),
        )


def _request_ids(requests: list[Request] | None) -> list[int]:
    if not requests:
        return []
    return [req.id for req in requests]


def _merge_connector_metadata(
    left: KVConnectorMetadata,
    right: KVConnectorMetadata | None,
) -> KVConnectorMetadata:
    if right is None:
        return left
    return KVConnectorMetadata(
        connector_name=right.connector_name if right.has_work else left.connector_name,
        loads=[*left.loads, *right.loads],
        saves=[*left.saves, *right.saves],
        preempted_request_ids=[
            *left.preempted_request_ids,
            *right.preempted_request_ids,
        ],
    )


class LLMWorker(Worker):
    def __init__(
        self,
        env: simpy.Environment,
        id: int,
        engine: LLMEngine,
        psla_config: PSLAConfig,
        worker_config: WorkerConfig,
        block_size: int,
        batching: str,
        kv_transfer_config: KVTransferConfig,
        hardware: HardwareContext,
        model_spec: ModelSpec,
        placement: TopologyPlacement,
        max_parallem_sum: int,
        max_occupy_ratio: float = 1,
        parallel_config: ParallelConfig | None = None,
        moe_config: MoEModelConfig | None = None,
        expert_placement: ExpertPlacement | None = None,
        latency_backend_type: str = "operator_table",
        latency_fallback: str = "table_first",
        operator_backend: str | None = None,
        decode_context_bucket: int = 128,
        decode_attention_grouping: str = "bucketed",
        cuda_graph_sizes: tuple[int, ...] = (),
        random_seed: int = 0,
        max_num_batched_tokens: int | None = DEFAULT_MAX_NUM_BATCHED_TOKENS,
        kv_allocation_mode: str = "eager",
        prefix_cache_enabled: bool | None = None,
        memory_system_profile: MemorySystemProfile | HBMResidentProfile | None = None,
    ):
        super().__init__(env, id)
        self.hardware_context = hardware
        self.engine = engine

        self.role = worker_config.role
        self.hardware = worker_config.hardware
        self.device = hardware.device(worker_config.hardware, worker_config.hardware_overrides)
        self.network = worker_config.network
        self.nettype = worker_config.nettype
        self.model = psla_config.model
        self.model_spec = model_spec
        self.parallel_config = parallel_config or ParallelConfig.default()
        self.moe_config = moe_config or model_spec.moe
        self.expert_placement = expert_placement
        self.rank_info = worker_config.rank_info or ParallelRankInfo()
        self.global_rank = self.rank_info.global_rank
        self.tp_rank = self.rank_info.tp_rank
        self.pp_rank = self.rank_info.pp_rank
        self.dp_rank = self.rank_info.dp_rank
        self.rank_in_dp_group = self.rank_info.rank_in_dp_group
        self.kv_cache_group_id = self.rank_info.kv_cache_group_id
        self.placement = placement
        self.device_index = placement.device_index(self.id)

        self.block_size = block_size
        self.cache_config = CacheConfig(
            self.block_size,
            self.device,
            self.model_spec,
            parallel_config=self.parallel_config,
            rank_info=self.rank_info,
            expert_placement=self.expert_placement,
            prefix_cache_enabled=prefix_cache_enabled,
            prefix_state_snapshots_enabled=bool(
                memory_system_profile is not None
                and memory_system_profile.prefix_snapshot_capacity_bytes_per_rank > 0
            ),
            prefix_snapshot_capacity_bytes=(
                memory_system_profile.prefix_snapshot_capacity_bytes_per_rank
                if memory_system_profile is not None else 0
            ),
        )
        if isinstance(memory_system_profile, HBMResidentProfile):
            self.memory_system = HBMResidentMemorySystem(
                memory_system_profile, model_spec, self.device, self.cache_config,
            )
        elif memory_system_profile is None:
            self.memory_system = None
        elif model_spec.sparse_attention is not None:
            if self.parallel_config.enable_expert_parallel:
                raise ConfigurationError("sparse HBF research mapping requires EP=1")
            memory_class = (CEDEngramMemorySystem
                            if model_spec.sparse_attention.kv_source_layers
                            else SparseMoeMemorySystem)
            self.memory_system = memory_class(
                memory_system_profile, model_spec, self.device,
                tensor_parallel_size=self.parallel_config.tensor_parallel_size,
                tp_rank=self.tp_rank,
            )
        elif (model_spec.is_mla and model_spec.is_moe
              and model_spec.weight_components
              and model_spec.module_dtype("routed_expert") == "int4_wo"):
            if self.parallel_config.enable_expert_parallel:
                raise ConfigurationError("MLA INT4 MoE HBF mapping requires EP=1")
            self.memory_system = MLAMoeMemorySystem(
                memory_system_profile, model_spec, self.device,
                tensor_parallel_size=self.parallel_config.tensor_parallel_size,
                tp_rank=self.tp_rank,
            )
        elif (not model_spec.is_moe and model_spec.weight_components
              and not model_spec.is_mla
              and all(mixer == "full_attention" for mixer in model_spec.layer_mixers)):
            self.memory_system = DenseAttentionMemorySystem(
                memory_system_profile, model_spec, self.device,
                tensor_parallel_size=self.parallel_config.tensor_parallel_size,
                tp_rank=self.tp_rank,
            )
        elif model_spec.is_moe and model_spec.is_hybrid:
            if self.parallel_config.enable_expert_parallel:
                raise ConfigurationError("hybrid HBF path currently requires EP=1")
            self.memory_system = HybridMoeMemorySystem(
                memory_system_profile, model_spec, self.device,
                tensor_parallel_size=self.parallel_config.tensor_parallel_size,
                tp_rank=self.tp_rank,
            )
        else:
            self.memory_system = HbfSramMemorySystem(
                memory_system_profile, model_spec, self.device,
                tensor_parallel_size=self.parallel_config.tensor_parallel_size,
                pipeline_parallel_size=self.parallel_config.pipeline_parallel_size,
            )
        self._pending_resource_events: list[dict[str, Any]] = []
        self._pending_memory_counter: dict[str, Any] | None = None
        # The operator kernel consumes a near-memory tile. HBF backing
        # transfers are scheduled by memory_system, so static remote-tier
        # pricing here would charge the same transfer twice.
        execution_device = replace(self.device, placement={}) if self.memory_system else self.device
        self.preempted_cnt = 0
        self.step_log: list[dict] = []
        # Requests waiting out the asynchronous-scheduling lag: [request, steps left].
        self._pending_admission: list[list] = []
        self.pending_connector_metadata: KVConnectorMetadata | None = None

        backend_name = worker_config.operator_backend or operator_backend
        fallback = effective_fallback(latency_backend_type, latency_fallback)
        # A derived device without its own tables borrows its base device's;
        # the latency backend rescales them (see OperatorTableLatencyBackend).
        self.operator_device = (
            hardware.operator_data_device(self.device) if fallback != "analytical_only" else None
        )
        self.operator_package = (
            hardware.operator_package(
                (self.operator_device or self.device).device_id, backend_name
            )
            if fallback != "analytical_only"
            else None
        )
        # Measured collectives stay valid only while the interconnect is the
        # one they were measured on.
        comm_package = self.operator_package
        if (
            self.operator_device is not None
            and self.operator_device is not self.device
            and self.operator_device.interconnect_signature != self.device.interconnect_signature
        ):
            comm_package = None
        # One checklist per worker: compute and communication misses together.
        self.missing_report = MissingShapeReport()
        self.collective_model = collective_model_for(
            self.device,
            self.placement,
            hardware.links,
            comm_package,
            fallback=fallback,
            missing_report=self.missing_report,
        )
        self.parallel_communicator = ParallelCommunicator(
            placement=self.placement,
            collective_model=self.collective_model,
            workers=self.engine.workers,
            worker_id=self.id,
            rank_info=self.rank_info,
            parallel_config=self.parallel_config,
            # Collectives move activations, not weights: bf16 all-reduce and
            # DeepEP rows, even for fp8/nvfp4 checkpoints.
            dtype=self.model_spec.activation_dtype,
        )

        self.latency_backend = build_latency_backend(
            backend_type=latency_backend_type,
            device=execution_device,
            model=self.model_spec,
            package=self.operator_package,
            table_device=self.operator_device,
            parallel_config=self.parallel_config,
            rank_info=self.rank_info,
            communicator=self.parallel_communicator,
            expert_placement=self.expert_placement,
            fallback=fallback,
            decode_context_bucket=decode_context_bucket,
            decode_attention_grouping=decode_attention_grouping,
            cuda_graph_sizes=cuda_graph_sizes,
            random_seed=random_seed + id,
            missing_report=self.missing_report,
            service_profile=getattr(self.engine, "hbf_service_profile", None),
        )
        if isinstance(self.memory_system, SparseMoeMemorySystem):
            self.latency_backend.internal_token_tile_limit = self.memory_system._max_token_tile()
            self.latency_backend.score_stack_count = self.memory_system.profile.stacks
        elif (isinstance(self.memory_system, HybridMoeMemorySystem)
              and hasattr(self.latency_backend, "internal_token_tile_limit")):
            self.latency_backend.internal_token_tile_limit = self.memory_system._max_token_tile()
        self.owned_expert_ids = (
            self.expert_placement.experts_for_rank(self.rank_info)
            if self.expert_placement is not None
            else []
        )

        self.kv_transfer_config = kv_transfer_config.with_worker_defaults(
            worker_config.role,
            kv_rank=id,
        )
        self.connector = KVConnectorFactory.create_connector(
            self.kv_transfer_config,
            self.cache_config,
        )

        if batching == "paged-attn":
            self.scheduler = LLMPagedAttnScheduler(
                self.id,
                cache_config=self.cache_config,
                max_parallem_sum=max_parallem_sum,
                max_occupy_ratio=max_occupy_ratio if self.role != "prefill" else 1,
                connector=self.connector,
                max_num_batched_tokens=max_num_batched_tokens,
                kv_allocation_mode=kv_allocation_mode,
                on_preempt=self._on_preempt,
            )
        elif batching == "static":
            self.scheduler = LLMStaticScheduler(
                max_parallem_sum=max_parallem_sum,
                connector=self.connector,
            )
        else:
            self.scheduler = LLMDynamicScheduler(
                max_parallem_sum=max_parallem_sum,
                connector=self.connector,
            )
        if (latency_backend_type == "hbf_service" or os.environ.get("TOKENSIM_STATIC_QUEUE0") == "1") and not self.cache_config.prefix_caching and isinstance(self.scheduler, LLMPagedAttnScheduler):
            self.scheduler.block_manager.gpu_allocator.pool.prefer_recycled = True
            self.scheduler.block_manager.cpu_allocator.pool.prefer_recycled = True
        if self.memory_system is not None and hasattr(self.memory_system, "configure_prefix"):
            self.memory_system.configure_prefix(self.cache_config)

        self.status = WorkerStatus.WAITING
        self.action = self.env.process(self.run())

    def workload(self):
        return self.scheduler.workload()

    def _on_preempt(self, request: Request) -> None:
        # The scheduler just released this request's BlockManager KV. The
        # matching finite rank states must be dropped before recomputation
        # can start at token zero on every TP peer.
        for worker in self.engine.memory_peers(self):
            if worker.memory_system is not None:
                worker.memory_system.release_request(request.id)

    def cpu_workload(self):
        return self.scheduler.cpu_workload()

    def step(self, requests: list[Request], latency: float):
        for request in requests:
            was_prefill = request.is_prefill
            request.last_worker_id = getattr(self, "id", None)
            request.advance(self.env, latency, len(requests))
            if was_prefill and not request.is_prefill:
                self.engine.record_request_completion("prefill", request)
            if request.is_done:
                self.engine.record_request_completion("decode", request)
                peers = (
                    self.engine.memory_peers(self)
                    if hasattr(self.engine, "memory_peers") else [self]
                )
                for worker in peers:
                    if getattr(worker, "memory_system", None) is not None:
                        worker.memory_system.release_request(request.id)

    def estimate_transfer_latency(self, remote_id: int, num_blocks: int) -> float:
        """Seconds to move ``num_blocks`` KV blocks to another worker."""
        if num_blocks == 0 or self.id == remote_id:
            return 0.0
        bytes_ = int(num_blocks * self.cache_config.block_size * self.cache_config.size_per_token)
        return self.parallel_communicator.estimate_point_to_point(bytes_, remote_id)

    def run(self):
        while True:
            if self.status == WorkerStatus.RUNNING and not self.msg_queue.items:
                self.send_task(self, Task.STEP)
            msg = yield self.msg_queue.get()

            try:
                match msg.task:
                    case Task.ADD:
                        if msg.metadata is not None:
                            self.pending_connector_metadata = msg.metadata
                        lag = self.engine.serving.admission_lag_steps
                        if lag and self.status == WorkerStatus.RUNNING:
                            # Busy worker: the next step is already scheduled, so the
                            # request skips it plus ``lag - 1`` more step boundaries.
                            self._pending_admission.extend([req, lag + 1] for req in msg.requests or [])
                        else:
                            self.scheduler.add_requests(msg.requests or [])
                        self.status = WorkerStatus.RUNNING

                    case Task.STEP:
                        if self.status != WorkerStatus.RUNNING:
                            raise SimulationStateError(
                                f"worker {self.id} received STEP while {self.status}"
                            )
                        self.connector.set_simulation_time(self.env.now)
                        self._release_pending_admissions()
                        schedule_output = self.scheduler.schedule_output()
                        connector_metadata = _merge_connector_metadata(
                            schedule_output.connector_metadata,
                            self.pending_connector_metadata,
                        )
                        self.pending_connector_metadata = None
                        self.connector.handle_preemptions(connector_metadata)
                        self.connector.bind_connector_metadata(connector_metadata)

                        load_latency = self.connector.start_load_kv()
                        if load_latency:
                            yield self.env.timeout(load_latency)

                        if schedule_output.preempted:
                            self.preempted_cnt += len(schedule_output.preempted)

                        running = schedule_output.running
                        if running:
                            step_start = self.env.now
                            for req in running:
                                if req.is_prefill and req.first_scheduled_at is None:
                                    req.first_scheduled_at = step_start
                            latency = self.dynamic_batch(running)
                            if getattr(self.engine, "export_steps", False):
                                self._log_step(step_start, latency, running, schedule_output)
                            if latency:
                                yield self.env.timeout(latency)
                            self.step(running, latency)
                            running = self.scheduler.update(running)
                            self.connector.set_simulation_time(self.env.now)
                            save_latency = self.connector.wait_for_save()
                            if save_latency:
                                yield self.env.timeout(save_latency)
                            worker_meta = self.connector.build_connector_worker_meta()
                            self.scheduler.update_connector_output(worker_meta)

                            if self.role == "prefill":
                                # Hand over requests whose prompt is complete;
                                # partially prefilled ones keep their chunks here.
                                completed = [
                                    req for req in running if not req.is_context_build
                                ]
                                if completed:
                                    self.engine.dispatch_prefill_to_decode(self, completed)
                                    self.scheduler.running = [
                                        req for req in self.scheduler.running if req.is_context_build
                                    ]
                                    running = self.scheduler.running

                        if not running and not self.scheduler.waiting:
                            if self._pending_admission:
                                # Idle engine: queued requests are picked up at once.
                                self.scheduler.add_requests([req for req, _ in self._pending_admission])
                                self._pending_admission = []
                            else:
                                self.status = WorkerStatus.WAITING

                    case Task.STOP:
                        self.status = WorkerStatus.STOPPED
                        break
            except Exception as exc:
                logger.exception(
                    "worker %s failed while handling %s for requests=%s metadata=%s",
                    self.id,
                    msg.task,
                    _request_ids(msg.requests),
                    msg.metadata,
                )
                self.engine.record_worker_failure(self.id, exc)
                # A broken memory/queue state must not process later arrivals.
                # Let SimPy abort env.run immediately with this first error;
                # the engine still retains its worker id and original cause.
                raise

    def _step_route_table(self, requests: list[Request]) -> StepRouteTable | None:
        """One vectorized evaluation of this step's synthetic uniform routes."""
        model = getattr(self.latency_backend, "model", None)
        moe = getattr(model, "moe", None)
        if moe is None or not getattr(moe, "enabled", False) or not requests:
            return None
        routing = moe.routing
        mode = getattr(routing, "synthetic_mode", None)
        if mode == "token_layer_uniform":
            first = 0
        elif mode == "token_hash_then_uniform":
            first = int(routing.hash_router_layers)
        else:
            return None
        if any(getattr(req, key, None) is not None for req in requests for key in (
            "prefill_expert_histogram", "decode_expert_histogram", "expert_histogram",
        )):
            return None
        layers = [layer for layer in moe.moe_layer_indices(model.num_layers) if layer >= first]
        if not layers:
            return None
        segments = [(req.id, int(req.num_computed_tokens), int(req.step_tokens))
                    for req in requests]
        return StepRouteTable(
            seed=routing.seed, experts=moe.num_experts, top_k=moe.num_experts_per_tok,
            segments=segments, layers=layers,
        )

    def dynamic_batch(self, requests: list[Request]) -> float:
        router = getattr(self.latency_backend, "expert_routing", None)
        table = self._step_route_table(requests) if router is not None else None
        if table is None:
            return self._dynamic_batch(requests)
        peers = self.engine.memory_peers(self) if self.memory_system is not None else [self]
        routers = [router, *(
            worker.memory_system.router for worker in peers
            if getattr(worker.memory_system, "router", None) is not None
        )]
        route_cache = StepRouteHistogramCache()
        route_cache.install_table(table)
        previous = [instance.step_cache for instance in routers]
        for instance in routers:
            instance.step_cache = route_cache
        try:
            return self._dynamic_batch(requests, route_cache=route_cache)
        finally:
            for instance, cache in zip(routers, previous):
                instance.step_cache = cache
            route_cache.clear()

    def _dynamic_batch(self, requests: list[Request], route_cache=None) -> float:
        restore_s, restore_events = self._prepare_prefix_state(requests)
        ready_s = self.env.now + restore_s
        if isinstance(self.memory_system, HBMResidentMemorySystem):
            baseline = self.latency_backend.estimate_step_latency(requests)
            per_rank = []
            for worker in self.engine.memory_peers(self):
                memory = worker.memory_system.process_step(
                    requests, ready_s, baseline,
                    step_report=self.latency_backend.last_step,
                )
                worker._pending_resource_events = (
                    restore_events.get(worker.global_rank, [])
                    + memory.pop("resource_events")
                )
                worker._pending_memory_counter = memory.pop("counter")
                per_rank.append((worker.global_rank, memory))
            critical = max(per_rank, key=lambda item: item[1]["exposed_stall_s"])[1]
            self.latency_backend.last_step["campaign_memory"] = {
                **critical,
                "tp_rank_exposed_stall_s": {
                    str(rank): restore_s + result["exposed_stall_s"]
                    for rank, result in per_rank
                },
                "prefix_snapshot_restore_s": restore_s,
            }
            self.latency_backend.last_step["campaign_memory"]["exposed_stall_s"] += restore_s
            latency = restore_s + baseline + critical["exposed_stall_s"]
            return latency + self._publish_prefix_state(requests, self.env.now + latency)
        if isinstance(self.memory_system, HybridMoeMemorySystem):
            peers = self.engine.memory_peers(self)
            routing_instances = [self.latency_backend.expert_routing]
            routing_instances.extend(worker.memory_system.router for worker in peers)
            owns_route_cache = route_cache is None
            if owns_route_cache:
                route_cache = StepRouteHistogramCache()
            for router in routing_instances:
                router.step_cache = route_cache
            try:
                baseline = self.latency_backend.estimate_step_latency(requests)
                head_us = self.latency_backend.last_step["components_us"].get("lm_head", 0.0)
                per_rank = []
                extra = ({"score_comm_schedule": self.latency_backend.score_comm_schedule}
                         if isinstance(self.memory_system, SparseMoeMemorySystem) else {})
                memory_kwargs = dict(
                    lm_head_latency_s=head_us * 1e-6,
                    expert_ids_by_layer=self.latency_backend.moe_expert_ids_by_layer,
                    layer_phase_budget_us=self.latency_backend.last_step["layer_phase_budget_us"],
                    step_overhead_budget_us=self.latency_backend.last_step["step_overhead_budget_us"],
                    **extra,
                )
                host_executor = getattr(self.engine, "host_memory_executor", None)
                if host_executor is not None and host_executor.owns(peers):
                    memory_results = host_executor.process_steps(peers, requests, ready_s, baseline, memory_kwargs, route_cache.table)
                else:
                    memory_results = [(worker, worker.memory_system.process_step(
                        requests, ready_s, baseline, **memory_kwargs)) for worker in peers]
                for worker, memory in memory_results:
                    worker._pending_resource_events = (
                        restore_events.get(worker.global_rank, [])
                        + memory.pop("resource_events")
                    )
                    worker._pending_memory_counter = memory.pop("counter")
                    per_rank.append((worker.global_rank, memory))
                critical_memory = max(per_rank, key=lambda item: item[1]["exposed_stall_s"])[1]
                self.latency_backend.last_step["campaign_memory"] = {
                    **critical_memory,
                        "tp_rank_exposed_stall_s": {
                            str(rank): restore_s + data["exposed_stall_s"]
                            for rank, data in per_rank
                        },
                        "prefix_snapshot_restore_s": restore_s,
                    }
                self.latency_backend.last_step["campaign_memory"]["exposed_stall_s"] += restore_s
                latency = restore_s + baseline + critical_memory["exposed_stall_s"]
                return latency + self._publish_prefix_state(requests, self.env.now + latency)
            finally:
                if owns_route_cache:
                    for router in routing_instances:
                        router.step_cache = None
                    route_cache.clear()
        baseline = self.latency_backend.estimate_step_latency(requests)
        if self.memory_system is None:
            return baseline
        head_us = getattr(self.latency_backend, "last_step", {}).get("components_us", {}).get("lm_head", 0.0)
        memory = self.memory_system.process_step(
            requests, ready_s, baseline, lm_head_latency_s=head_us * 1e-6
        )
        self._pending_resource_events = (
            restore_events.get(self.global_rank, []) + memory.pop("resource_events")
        )
        self._pending_memory_counter = memory.pop("counter")
        self.latency_backend.last_step["campaign_memory"] = memory
        memory["prefix_snapshot_restore_s"] = restore_s
        memory["exposed_stall_s"] += restore_s
        latency = baseline + memory["exposed_stall_s"]
        return latency + self._publish_prefix_state(requests, self.env.now + latency)

    def _prepare_prefix_state(self, requests: list[Request]) -> tuple[float, dict[int, list[dict]]]:
        if (not self.cache_config.prefix_caching or self.memory_system is None
                or not isinstance(self.scheduler, LLMPagedAttnScheduler)):
            return 0.0, {}
        manager = self.scheduler.block_manager.kv_cache_manager
        peers = self.engine.memory_peers(self)
        rank_ready = {peer.global_rank: self.env.now for peer in peers}
        rank_events: dict[int, list[dict]] = {peer.global_rank: [] for peer in peers}
        for req in requests:
            root_key = manager.context_keys(req, 1)[0]
            for peer in peers:
                if hasattr(peer.memory_system, "bind_prefix_request"):
                    peer.memory_system.bind_prefix_request(req, root_key)
            start = int(req.num_computed_tokens)
            missing = [peer for peer in peers
                       if req.id not in peer.memory_system.prefix_active_requests]
            if not start or not missing:
                continue
            if start % self.block_size:
                raise ConfigurationError("prefix restore requires a committed full-block boundary")
            keys = manager.context_keys(req, start // self.block_size)
            key = keys[-1]
            for peer in missing:
                memory = peer.memory_system
                if not memory.has_prefix_snapshot(key):
                    raise ConfigurationError("allocator prefix hit lacks finite state snapshot")
                rank = peer.global_rank
                rank_ready[rank], events = memory.restore_prefix(
                    req, key, start, keys=keys, ready_s=rank_ready[rank],
                )
                rank_events[rank].extend(events)
        restore_s = max(rank_ready.values(), default=self.env.now) - self.env.now
        for peer in peers:
            peer.memory_system.stats["exposed_stall_s"] += restore_s
        return restore_s, rank_events

    def _publish_prefix_state(self, requests: list[Request], ready_s: float) -> float:
        if self.memory_system is None:
            return 0.0
        peers = self.engine.memory_peers(self)
        for peer in peers:
            peer.memory_system.prefix_active_requests.update(req.id for req in requests)
        if (not self.cache_config.prefix_caching
                or not isinstance(self.scheduler, LLMPagedAttnScheduler)):
            return 0.0
        manager = self.scheduler.block_manager.kv_cache_manager
        boundaries = []
        for req in requests:
            start = int(req.num_computed_tokens)
            end = start + int(req.step_tokens)
            first = start // self.block_size + 1
            last = end // self.block_size
            if first > last:
                continue
            keys = manager.context_keys(req, last)
            boundaries.extend((keys[index - 1], index * self.block_size,
                               (index - 1) * self.block_size, req.id)
                              for index in range(first, last + 1))
        if not boundaries:
            return 0.0
        completed = ready_s
        rank_commit_s = {}
        for peer in peers:
            finish, events = peer.memory_system.publish_prefix_step(boundaries, ready_s)
            completed = max(completed, finish)
            rank_commit_s[str(peer.global_rank)] = finish - ready_s
            peer.memory_system.stats["exposed_stall_s"] += finish - ready_s
            peer._pending_resource_events.extend(events)
            counter = peer._pending_memory_counter
            if counter is not None and "counters" in counter:
                counter["counters"].update({
                    key: value for key, value in peer.memory_system.stats.items()
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                })
                counter["counters"]["prefix_snapshot_used_bytes"] = (
                    peer.memory_system.prefix_store.used_bytes
                )
        extra = completed - ready_s
        campaign = self.latency_backend.last_step.get("campaign_memory")
        if campaign is not None:
            campaign["prefix_snapshot_commit_s"] = extra
            campaign["exposed_stall_s"] += extra
            if "tp_rank_exposed_stall_s" in campaign:
                for rank, commit_s in rank_commit_s.items():
                    campaign["tp_rank_exposed_stall_s"][rank] += commit_s
        return extra

    def _release_pending_admissions(self) -> None:
        if not self._pending_admission:
            return
        ready = []
        for entry in self._pending_admission:
            entry[1] -= 1
            if entry[1] <= 0:
                ready.append(entry[0])
        if ready:
            self._pending_admission = [e for e in self._pending_admission if e[1] > 0]
            self.scheduler.add_requests(ready)

    def _log_step(self, start: float, latency: float, running: list[Request], schedule_output) -> None:
        """One row of the step timeline (``--export_steps``)."""
        block_manager = getattr(self.scheduler, "block_manager", None)
        used = total = None
        if block_manager is not None:
            _, used, total = block_manager.get_gpu_status()
        visible_counts: dict[float, int] = {}
        for req in running:
            if req.num_computed_tokens + req.step_tokens < req.context_len:
                continue
            delay = (
                req.output_delay + req.output_delay_per_running * len(running)
                if req.is_prefill else req.visible_output_delay_s
            )
            visible_at = start + latency + delay
            visible_counts[visible_at] = visible_counts.get(visible_at, 0) + 1
        row = {
                "worker": self.id,
                "t": start,
                "latency": latency,
                "step_end_s": start + latency,
                "produced_output_tokens": sum(visible_counts.values()),
                "output_count_authoritative": self.engine._is_schedulable_worker(self),
                "visible_output_time_counts": [
                    {"time_s": at, "count": count} for at, count in sorted(visible_counts.items())
                ],
                "running": len(running),
                "waiting": len(self.scheduler.waiting),
                "preempted": len(schedule_output.preempted),
                "kv_blocks_used": used,
                "kv_blocks_total": total,
                "scheduled_requests": [
                    {"id": req.id, "query_tokens": req.step_tokens,
                     "computed_tokens": req.num_computed_tokens,
                     "context_len": req.context_len, "generated_tokens": req.generation_idx,
                     "kv_blocks": block_manager.get_num_blocks(req) if block_manager else None,
                     "recomputing": req.needs_recompute}
                    for req in running
                ],
                **getattr(self.latency_backend, "last_step", {}),
            }
        self.engine.emit_campaign_event("step", row, worker=self, sim_time_s=start)
        if self.engine.campaign_event_sink is not None:
            step = getattr(self.latency_backend, "last_step", {})
            prefill_tokens = int(step.get("prefill_tokens", 0))
            decode_tokens = int(step.get("decode_tokens", 0))
            phase = "mixed" if prefill_tokens and decode_tokens else "prefill" if prefill_tokens else "decode"
            self.engine.emit_campaign_event("operator", {
                "operator": "step_composition",
                "kind": (
                    "hbm_resident_operator" if isinstance(self.memory_system, HBMResidentMemorySystem)
                    else "dense_gqa_hbf" if isinstance(self.memory_system, DenseAttentionMemorySystem)
                    else "mla_int4_moe" if isinstance(self.memory_system, MLAMoeMemorySystem)
                    else "ced_sparse_engram_moe" if isinstance(self.memory_system, CEDEngramMemorySystem)
                    else "compressed_sparse_moe" if isinstance(self.memory_system, SparseMoeMemorySystem)
                    else ("hybrid_kda_mla_moe" if self.model_spec.linear_attention.kind == "kda"
                     else "hybrid_gdn_moe")
                    if isinstance(self.memory_system, HybridMoeMemorySystem)
                    else "gdn2_recurrent_block" if self.memory_system else "step_composition"
                ),
                "layer": None,
                "layer_count": self.model_spec.num_layers,
                "phase": phase,
                "status": "modeled",
                "source_id": (
                    f"analytical:{self.device.family}:{self.device.device_id}"
                    if self.engine.latency_backend_type == "analytical"
                    else "composite:operator_table"
                ),
                "evidence_grade": "D" if self.engine.latency_backend_type == "analytical" else None,
                "backend": self.engine.latency_backend_type,
                "source_status": "analytical" if self.engine.latency_backend_type == "analytical" else "mixed",
                "precision": self.model_spec.activation_dtype,
                "shape": {"batch": len(running), "tokens": step.get("tokens"),
                          "prefill_tokens": prefill_tokens, "decode_tokens": decode_tokens},
                "calls": 1,
                "latency_s": latency,
                "flops": float(step.get("flops", 0.0)),
                "bytes": float(step.get("weight_bytes", 0.0) + step.get("kv_bytes", 0.0)
                               + step.get("state_bytes", 0.0) + step.get("activation_bytes", 0.0)
                               + step.get("scale_bytes", 0.0)
                               + step.get("engram_weight_bytes", 0.0)),
                "weight_bytes": float(step.get("weight_bytes", 0.0)),
                "kv_bytes": float(step.get("kv_bytes", 0.0)),
                "state_read_bytes": float(step.get("state_bytes", 0.0)) / 2,
                "state_write_bytes": float(step.get("state_bytes", 0.0)) / 2,
                "activation_bytes": float(step.get("activation_bytes", 0.0)),
                "scale_bytes": (float(step["scale_bytes"])
                                if step.get("scale_bytes") is not None else None),
                "comm_bytes": float(step.get("comm_bytes", 0.0)),
                "engram_bytes": (float(step.get("engram_weight_bytes", 0.0))
                                 if isinstance(self.memory_system, CEDEngramMemorySystem)
                                 else None),
                "compressor_bytes": None,
                "indexer_bytes": None,
                "tensor_class": "mixed_operator_work",
            }, worker=self, sim_time_s=start)
            for worker in self.engine.memory_peers(self):
                for resource in worker._pending_resource_events:
                    self.engine.emit_campaign_event("resource", resource, worker=worker, sim_time_s=start)
                if worker._pending_memory_counter is not None:
                    self.engine.emit_campaign_event(
                        "counter", worker._pending_memory_counter, worker=worker,
                        sim_time_s=start,
                    )
        for worker in self.engine.memory_peers(self):
            worker._pending_resource_events = []
            worker._pending_memory_counter = None
        if self.engine.retain_step_log:
            self.step_log.append(row)


class LLMEngine(Worker):
    def __init__(
        self,
        env: simpy.Environment,
        block_size: int,
        batching: str,
        kv_transfer_config: KVTransferConfig,
        psla_config: PSLAConfig,
        cluster_config: ClusterConfig,
        hardware: HardwareContext,
        prefill_worker_pool_type: str,
        decode_worker_pool_type: str,
        max_parallem_sum: int,
        max_occupy_ratio: float = 1,
        parallel_config: ParallelConfig | None = None,
        latency_backend_type: str = "operator_table",
        latency_fallback: str = "table_first",
        operator_backend: str | None = None,
        decode_context_bucket: int = 128,
        decode_attention_grouping: str = "bucketed",
        cuda_graph_sizes: tuple[int, ...] = (),
        random_seed: int = 0,
        debug_print: bool = False,
        max_num_batched_tokens: int | None = DEFAULT_MAX_NUM_BATCHED_TOKENS,
        kv_allocation_mode: str = "eager",
        prefix_cache_enabled: bool | None = None,
        dp_affinity_policy: str = "round_robin",
        memory_system_profile_path: str | None = None,
        hbf_service_profile: str | None = None,
        effective_max_context_tokens: int | None = None,
    ):
        super().__init__(env, -1)
        # Serving-runtime overheads (benchmark.py sets them from the CLI).
        self.serving = ServingOverheads()
        self.campaign_event_sink: Callable[[dict[str, Any]], None] | None = None
        self.campaign_event_sequence = 0
        self.retain_step_log = True

        prefill_worker_pool_type = prefill_worker_pool_type.lower()
        decode_worker_pool_type = decode_worker_pool_type.lower()

        pool_type_map = {
            "round_robin": RoundRobinWorkerPool,
            "least_gpu_memory": LeastGpuMemoryWorkerPool,
            "balanced_load": BalancedLoadWorkerPool,
        }
        self.hardware = hardware
        self.parallel_config = parallel_config or ParallelConfig.default()
        self.debug_printer = RequestCompletionDebugPrinter(debug_print)
        self.model_spec = hardware.model(psla_config.model).with_moe_override(
            psla_config.moe_config
        )
        self.moe_config = self.model_spec.moe
        if self.model_spec.required_latency_backend is not None and self.model_spec.required_latency_backend != latency_backend_type:
            raise ConfigurationError("model capability contract requires backend " + self.model_spec.required_latency_backend)
        self.expert_placement = build_expert_placement(
            self.moe_config,
            self.parallel_config,
            total_layers=self.model_spec.num_layers,
        )
        self.latency_backend_type = latency_backend_type
        self.latency_fallback = latency_fallback
        self.max_num_batched_tokens = max_num_batched_tokens
        self.prefix_cache_enabled = prefix_cache_enabled
        if dp_affinity_policy not in {"round_robin", "stable_hash"}:
            raise ConfigurationError("dp_affinity_policy must be round_robin or stable_hash")
        self.dp_affinity_policy = dp_affinity_policy
        self.memory_system_profile_path = memory_system_profile_path
        self.hbf_service_profile = hbf_service_profile
        if latency_backend_type == "hbf_service" and memory_system_profile_path:
            raise ConfigurationError("fast HBF service replaces the old memory path; both cannot be enabled")
        if latency_backend_type == "hbf_service" and prefix_cache_enabled is not False:
            raise ConfigurationError("phase2 fast backend requires explicit prefix-off until complete state reuse is validated")
        if effective_max_context_tokens is not None and effective_max_context_tokens < 1:
            raise ConfigurationError("effective_max_context_tokens must be positive")
        self.effective_max_context_tokens = effective_max_context_tokens
        if memory_system_profile_path:
            profile_mode = json.loads(Path(memory_system_profile_path).read_text()).get("mode")
            self.memory_system_profile = (
                HBMResidentProfile.from_file(memory_system_profile_path)
                if profile_mode == "hbm_resident"
                else MemorySystemProfile.from_file(memory_system_profile_path)
            )
        else:
            self.memory_system_profile = None
        if self.model_spec.sparse_attention is not None and self.memory_system_profile is None:
            raise ConfigurationError(
                "compressed sparse attention currently needs its finite HBF memory path; "
                "A0/A1 placement and queue semantics are not implemented"
            )
        if self.memory_system_profile is not None and latency_backend_type != "analytical":
            raise ConfigurationError(
                "the current campaign HBF tile path requires analytical kernel costs; "
                "operator tables measured against another memory placement are not interchangeable"
            )

        worker_configs = cluster_config.workers(self.parallel_config)
        self.placement = build_topology_placement(cluster_config, worker_configs, hardware)
        self.workers: list[LLMWorker] = []
        self.workers = [
            LLMWorker(
                env=env,
                id=id,
                engine=self,
                psla_config=psla_config,
                worker_config=worker_config,
                block_size=block_size,
                batching=batching,
                kv_transfer_config=kv_transfer_config,
                hardware=hardware,
                model_spec=self.model_spec,
                placement=self.placement,
                max_parallem_sum=max_parallem_sum,
                max_occupy_ratio=max_occupy_ratio,
                parallel_config=self.parallel_config,
                moe_config=self.moe_config,
                expert_placement=self.expert_placement,
                latency_backend_type=latency_backend_type,
                latency_fallback=latency_fallback,
                operator_backend=operator_backend,
                decode_context_bucket=decode_context_bucket,
                decode_attention_grouping=decode_attention_grouping,
                cuda_graph_sizes=cuda_graph_sizes,
                random_seed=random_seed,
                max_num_batched_tokens=max_num_batched_tokens,
                kv_allocation_mode=kv_allocation_mode,
                prefix_cache_enabled=prefix_cache_enabled,
                memory_system_profile=self.memory_system_profile,
            )
            for id, worker_config in enumerate(worker_configs)
        ]
        for worker in self.workers:
            worker.parallel_communicator.workers = self.workers
            if (worker.cache_config.prefix_caching
                    and isinstance(worker.scheduler, LLMPagedAttnScheduler)
                    and worker.memory_system is not None):
                manager = worker.scheduler.block_manager.kv_cache_manager
                manager.snapshot_available = (
                    lambda key, owner=worker: all(
                        peer.memory_system.has_prefix_snapshot(key)
                        for peer in self.memory_peers(owner)
                    )
                )
                manager.snapshot_evicted = (
                    lambda key, owner=worker: [
                        peer.memory_system.drop_prefix_snapshot(key)
                        for peer in self.memory_peers(owner)
                    ]
                )
        for worker in self.workers:
            if (worker.cache_config.prefix_caching
                    and self._is_schedulable_worker(worker)
                    and isinstance(worker.scheduler, LLMPagedAttnScheduler)):
                manager = worker.scheduler.block_manager
                for peer in self.memory_peers(worker):
                    if isinstance(peer.memory_system, HBMResidentMemorySystem):
                        peer.memory_system.bind_block_manager(manager)

        idle_fabrics = []
        for worker in self.workers:
            fabric = getattr(getattr(worker, "memory_system", None), "fabric", None)
            if fabric is not None and fabric.enable_idle_templates:
                idle_fabrics.append(fabric)
        self.idle_wave_template_pool = (
            IdleWaveTemplatePool() if len(idle_fabrics) > 1 else None
        )
        if self.idle_wave_template_pool is not None:
            for fabric in idle_fabrics:
                fabric.bind_shared_idle_templates(self.idle_wave_template_pool)

        self.prefill_workers = self._build_worker_pool(
            [
                worker
                for worker in self.workers
                if worker.role == "hybrid" or worker.role == "prefill"
                if self._is_schedulable_worker(worker)
            ],
            pool_type_map[prefill_worker_pool_type],
        )
        self.decode_workers = self._build_worker_pool(
            [
                worker
                for worker in self.workers
                if worker.role == "hybrid" or worker.role == "decode"
                if self._is_schedulable_worker(worker)
            ],
            pool_type_map[decode_worker_pool_type],
        )

        self.connector_stats = ConnectorStats()
        # First exception raised by a worker step (e.g. MissingOperatorDataError
        # under table_only); the simulation stops and the caller re-raises it.
        self.failure: tuple[int, Exception] | None = None
        self.action = self.env.process(self.run())

    def record_worker_failure(self, worker_id: int, error: Exception) -> None:
        if self.failure is None:
            self.failure = (worker_id, error)

    def raise_if_failed(self) -> None:
        """Re-raise the worker exception that stopped the simulation, if any."""
        if self.failure is not None:
            worker_id, error = self.failure
            raise SimulationStateError(f"worker {worker_id} failed: {error}") from error

    def start_debug_clock(self, wall_start: float | None = None) -> None:
        self.debug_printer.start(wall_start)

    def set_campaign_event_sink(
        self,
        sink: Callable[[dict[str, Any]], None] | None,
        *,
        retain_steps: bool = False,
    ) -> None:
        """Stream campaign events without retaining every step in worker memory."""
        self.campaign_event_sink = sink
        self.retain_step_log = bool(retain_steps)
        if sink is not None:
            self.export_steps = True
            for worker in self.workers:
                memory = worker.memory_system
                if memory is None:
                    continue
                ssd_backing = (
                    getattr(getattr(memory, "profile", None), "mode", None) == "hbm_ssd"
                    and getattr(memory, "backing_tier", None) == "ssd"
                )
                capabilities = (
                    ("hbm_resident_model_state" if isinstance(memory, HBMResidentMemorySystem)
                     else "dense_gqa_full_kv" if isinstance(memory, DenseAttentionMemorySystem)
                     else "mla_int4_moe_compressed_kv" if isinstance(memory, MLAMoeMemorySystem)
                     else "ced_sparse_engram_moe_kv" if isinstance(memory, CEDEngramMemorySystem)
                     else "compressed_sparse_moe_kv" if isinstance(memory, SparseMoeMemorySystem)
                     else ("hybrid_kda_mla_moe_kv" if worker.model_spec.linear_attention.kind == "kda"
                      else "hybrid_gdn_moe_kv")
                     if isinstance(memory, HybridMoeMemorySystem)
                     else "gdn2_state_spill", "modeled", None),
                    ("embedding_page_access_model", "modeled",
                     "deterministic synthetic rows from block hashes and token positions; no cross-step embedding cache"),
                    ("embedding_real_token_ids", "not_modeled",
                     "anonymous length trace has no actual token IDs or measured embedding locality"),
                    ("ssd_gc" if ssd_backing else "hbf_gc", "not_modeled",
                     "SSD garbage collection and endurance are outside this service model"
                     if ssd_backing else "FTL garbage collection and endurance are outside this service model"),
                    ("ssd_component_energy" if ssd_backing else "hbf_component_energy", "not_modeled",
                     "dynamic/static SSD/HBM/PCIe component energy parameters unavailable"
                     if ssd_backing else "dynamic/static component energy parameters unavailable"),
                    ("prefix_state_snapshot",
                     "modeled" if worker.cache_config.prefix_caching else "not_modeled",
                     ("finite non-KV block-boundary snapshots with a declared backing quota"
                      if memory.prefix_snapshot_required
                      else "ordinary full-attention KV blocks supply the prefix state")
                     if worker.cache_config.prefix_caching
                     else "prefix-off configuration"),
                )
                if (worker.model_spec.module_dtype("routed_expert") == "nvfp4_a8"
                        and "nvfp4" not in worker.device.peak_compute):
                    capabilities += ((
                        "fp4_weight_only_16bit_execution", "modeled",
                        "packed FP4 storage is retained; fused grade-D unpack/scale "
                        "and bounded fragment workspace feed BF16 tensor-core math; "
                        "the GPU has no native FP4 tensor pipe",
                    ),)
                if isinstance(memory, HBMResidentMemorySystem):
                    capabilities += (
                        ("finite_hbm_array", "modeled",
                         f"resident weights, causal request state and activation workspace share one "
                         f"{memory.profile.array_read_bytes_per_s / 1e12:g} TB/s HBM array and explicit usable capacity"),
                        ("hbm_work_source", "modeled",
                         "analytical per-step operator work bytes provide HBM traffic; memory roof overlaps kernel baseline"),
                    )
                elif isinstance(memory, DenseAttentionMemorySystem):
                    capabilities += (
                        ("module_weight_components", "modeled",
                         "per-module stored precision and TP placement from the selected checkpoint ledger"),
                        ("gqa_full_kv", "modeled",
                         "full-context K/V with local KV-head sharding and finite HBF page/cache/link resources"),
                    )
                elif isinstance(memory, MLAMoeMemorySystem):
                    capabilities += (
                        ("module_weight_components", "modeled",
                         "pinned Kimi-K2.7-Code text-only packed INT4 expert/BF16 scale/replicated I32 metadata and BF16 nonexpert components"),
                        ("mla_compressed_latent", "modeled",
                         "576-wide BF16 MLA latent replicated on every TP rank, 70,272 B/token across 61 layers"),
                        ("int4_weight_only_dequant", "modeled",
                         f"grade-D fused unpack/scale cost on FP16 execution path; "
                         f"no measured {worker.device.device_id} kernel table"),
                        ("synthetic_expert_routes", "modeled",
                         "deterministic token-layer uniform top-8; true router choices unavailable"),
                    )
                elif isinstance(memory, CEDEngramMemorySystem):
                    capabilities += (
                        ("module_weight_components", "modeled",
                         "pinned mixed-precision text headers and TP8 research placement; vision and DSpark excluded"),
                        ("ced_source_owned_compression", "modeled",
                         "four published packed KV/index-key sources with ratio-2 FP32 partial state and ratio-1 BF16 projection"),
                        ("ced_indexer_candidate", "modeled",
                         "eight index sources; compact int32 candidate/top-k IDs in bounded GPU workspace; latest block pinned, synthetic affine membership and analytical page occupancy"),
                        ("engram_row_sharded_hbf", "modeled",
                         "separate FP8 weight and scale pages, deterministic synthetic n-gram rows and BF16 TP reduction"),
                        ("engram_real_ngram_locality", "not_modeled",
                         "anonymous trace lacks token IDs and measured row locality"),
                        ("fp4_scale_tile_colocation", "modeled",
                         "packed FP4 expert bytes and scales share a weight tile by research assumption"),
                    )
                elif isinstance(memory, SparseMoeMemorySystem):
                    capabilities += (
                        ("module_weight_components", "modeled",
                         "pinned FP4/FP8/BF16/FP32/I64 components and TP4 research placement"),
                        ("compressed_sparse_indexer", "modeled",
                         "ratio-4 selected compressed history, ratio-128 full compressed history, window128; analytical cost"),
                        ("synthetic_hash_router", "modeled",
                         "first three layers use deterministic block-hash-derived token IDs; actual IDs/table unavailable"),
                        ("synthetic_sparse_selection", "modeled",
                         "uniform selected-page occupancy with bounded staging; actual index scores unavailable"),
                        ("fp4_scale_tile_colocation", "modeled",
                         "packed FP4 expert bytes and scales share a weight tile by research assumption"),
                    )
                elif isinstance(memory, HybridMoeMemorySystem):
                    capabilities += (
                        ("moe_token_layer_uniform", "modeled",
                         "deterministic independent uniform top-k; production expert routes are unavailable"),
                        ("module_weight_components", "modeled",
                         "per-module stored bytes and TP placement are explicit in the rank ledger"),
                    )
                    if any(component.dtype == "fp8_block"
                           for component in worker.model_spec.weight_components):
                        capabilities += (
                            ("mixed_fp8_weight_components", "modeled",
                             "per-module FP8/BF16/FP32 ledger includes 128x128 quantization scales"),
                            ("scale_tile_colocation", "modeled",
                             "scale bytes are packed into the associated weight cache tile; page locality is an analytical assumption"),
                        )
                for name, status, reason in capabilities:
                    self.emit_campaign_event("capability", {
                        "component": name, "status": status, "reason": reason,
                        "source_id": memory.profile.source_id, "evidence_grade": "D",
                        "architecture_id": memory.profile.architecture_id,
                    }, worker=worker)

    def emit_campaign_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        worker: LLMWorker | None = None,
        sim_time_s: float | None = None,
    ) -> None:
        sink = self.campaign_event_sink
        if sink is None:
            return
        self.campaign_event_sequence += 1
        sink({
            "schema_version": "hbf-event-v1",
            "event_type": event_type,
            "sequence": self.campaign_event_sequence,
            "sim_time_s": self.env.now if sim_time_s is None else sim_time_s,
            "replica_id": getattr(worker, "dp_rank", None),
            "rank_id": getattr(worker, "global_rank", None),
            "payload": payload,
        })

    def record_request_completion(self, event: str, request: Request) -> None:
        self.debug_printer.record(event, request, self.env.now)
        if event == "decode" and request.is_done:
            worker_id = request.last_worker_id
            worker = self.workers[worker_id] if worker_id is not None and 0 <= worker_id < len(self.workers) else None
            self.emit_campaign_event(
                "request_final",
                {
                    "id": request.id,
                    "status": "succeeded",
                    "arrival_s": request.arrival_at,
                    "source_arrival_s": request.source_timestamp,
                    "first_scheduled_s": request.first_scheduled_at,
                    "first_token_s": (
                        request.arrival_at + request.prefill_latency
                        if request.arrival_at is not None else None
                    ),
                    "completion_s": (
                        request.arrival_at + request.total_time
                        if request.arrival_at is not None else None
                    ),
                    "requested_input_tokens": request.prefill_len,
                    "requested_output_tokens": request.decode_len,
                    "produced_output_tokens": request.generation_idx,
                    "session_root_id": request.session_root_id,
                    "assigned_replica_id": getattr(request, "dp_rank", None),
                    "ttft_s": request.prefill_latency,
                    "tpot_s": (
                        request.decode_time_sum / (request.generation_idx - 1)
                        if request.generation_idx > 1 else None
                    ),
                    "e2e_s": request.total_time,
                    "recomputation_count": request.recomputation_count,
                    "recomputed_tokens": request.recomputed_tokens_total,
                },
                worker=worker,
            )

    def validate_request_capacity(self, requests: list[Request]) -> None:
        limit = getattr(self, "effective_max_context_tokens", None)
        if limit is not None:
            for req in requests:
                total = req.prefill_len + req.decode_len
                if total > limit:
                    raise ConfigurationError(
                        f"request {req.id} total_tokens={total} exceeds "
                        f"effective_max_context_tokens={limit}"
                    )
        # Real engines validate every rank; minimal scheduler adapters from
        # older callers expose only the two schedulable worker pools.
        all_workers = getattr(self, "workers", None)
        prefill_workers = (
            [worker for worker in all_workers if worker.role in {"hybrid", "prefill"}]
            if all_workers is not None else self.prefill_workers.workers
        )
        decode_workers = (
            [worker for worker in all_workers if worker.role in {"hybrid", "decode"}]
            if all_workers is not None else self.decode_workers.workers
        )
        role_pools = (
            (
                "prefill",
                prefill_workers,
                lambda req: req.num_logical_token_blocks,
            ),
            (
                "decode",
                decode_workers,
                lambda req: (req.prefill_len + req.decode_len + req.block_size - 1)
                // req.block_size,
            ),
        )
        for role, workers, required_blocks in role_pools:
            for worker in workers:
                block_manager = getattr(worker.scheduler, "block_manager", None)
                if block_manager is None:
                    continue
                available_blocks = (
                    block_manager.num_total_gpu_blocks - block_manager.watermark_blocks
                    - getattr(block_manager, "permanent_reserved_blocks", 0)
                )
                for req in requests:
                    cache_config = getattr(worker, "cache_config", getattr(worker.scheduler, "cache_config", None))
                    token_blocks = 0 if getattr(cache_config, "zero_token_kv", False) else required_blocks(req)
                    state_blocks_fn = getattr(cache_config, "request_state_blocks", None)
                    state_blocks = state_blocks_fn(req) if state_blocks_fn is not None else 0
                    needed = token_blocks + state_blocks
                    if needed > available_blocks:
                        raise ConfigurationError(
                            f"request {req.id} cannot fit on {role} worker {getattr(worker, 'id', '?')}: "
                            f"required_blocks={needed} (token={token_blocks}, state={state_blocks}), "
                            f"available_blocks={available_blocks}, prefill_len={req.prefill_len}, "
                            f"decode_len={req.decode_len}, block_size={req.block_size}"
                        )

    def _build_worker_pool(self, workers, pool_cls):
        if self.parallel_config.data_parallel_size > 1:
            return DataParallelWorkerPool(workers, pool_cls, affinity_policy=self.dp_affinity_policy)
        return pool_cls(workers)

    def memory_peers(self, worker: LLMWorker) -> list[LLMWorker]:
        if not isinstance(getattr(worker, "memory_system", None),
                          (HybridMoeMemorySystem, HBMResidentMemorySystem)):
            return [worker]
        return [
            peer for peer in self.workers
            if peer.dp_rank == worker.dp_rank and peer.pp_rank == worker.pp_rank
        ]

    def _is_schedulable_worker(self, worker: LLMWorker) -> bool:
        if self.parallel_config.world_size == 1:
            return True
        return worker.tp_rank == 0 and worker.pp_rank == 0

    def run(self):
        while True:
            msg = yield self.msg_queue.get()
            match msg.task:
                case Task.ADD:
                    self._send_to_prefill_worker(msg.requests)
                case Task.STOP:
                    self._broadcast_stop()
                    break

    def add_requests(self, requests: list[Request]):
        self._emit_arrivals(requests)
        self._stamp_output_delay(requests)
        self.send_task(self, Task.ADD, requests)

    def add_requests_burst(self, requests: list[Request]):
        self._emit_arrivals(requests)
        self._stamp_output_delay(requests)
        self._send_to_prefill_worker(requests)

    def _emit_arrivals(self, requests: list[Request]) -> None:
        for request in requests:
            self.emit_campaign_event("request_arrival", {
                "id": request.id,
                "arrival_s": request.arrival_at,
                "source_arrival_s": request.source_timestamp,
                "requested_input_tokens": request.prefill_len,
                "requested_output_tokens": request.decode_len,
                "chat_id": request.chat_id,
                "session_root_id": request.session_root_id,
            })

    def _stamp_output_delay(self, requests: list[Request] | None) -> None:
        delay = self.serving.output_delay_s
        per_running = self.serving.output_delay_per_running_s
        if delay or per_running:
            for req in requests or []:
                req.output_delay = delay
                req.output_delay_per_running = per_running

    def _send_to_prefill_worker(self, requests: list[Request] | None) -> None:
        if requests and self.serving.admission_delay_s > 0:
            self.env.process(self._admit_after_delay(requests))
            return
        self._dispatch_to_prefill_worker(requests)

    def _admit_after_delay(self, requests: list[Request]):
        yield self.env.timeout(self.serving.admission_delay_s)
        self._dispatch_to_prefill_worker(requests)

    def _dispatch_to_prefill_worker(self, requests: list[Request] | None) -> None:
        worker = self.prefill_workers.select_prefill_worker(
            requests[0] if requests else None
        )
        self.send_task(worker, Task.ADD, requests)

    def _broadcast_stop(self) -> None:
        for worker in self.workers:
            self.send_task(worker, Task.STOP)

    def dispatch_prefill_to_decode(
        self,
        sender: LLMWorker,
        requests: list[Request],
    ) -> None:
        if not requests:
            return
        num_requests = len(requests)
        num_per_worker = math.ceil(num_requests / len(self.decode_workers))
        for i in range(0, num_requests, num_per_worker):
            batch = requests[i : i + num_per_worker]
            worker = self.decode_workers.select_transfer_target(batch)
            request_block_counts = (
                sender.scheduler.block_manager.get_request_block_counts(batch)
            )
            num_blocks = sum(request_block_counts.values())
            connector = sender.connector
            uses_default_p2p = not hasattr(connector, "build_transfer_plan")
            if uses_default_p2p:
                connector = P2PConnector(sender.kv_transfer_config, sender.cache_config)
            latency = (
                sender.estimate_transfer_latency(worker.id, num_blocks)
                if uses_default_p2p or connector.name == "P2PConnector"
                else None
            )
            plan = connector.build_transfer_plan(
                requests=batch,
                source_worker_id=sender.id,
                target_worker_id=worker.id,
                kind="local" if sender is worker else "load",
                latency=latency,
                request_block_counts=request_block_counts,
            )
            sender_metadata = KVConnectorMetadata(
                connector_name=connector.name,
                saves=[plan],
            )
            receiver_metadata = KVConnectorMetadata(
                connector_name=connector.name,
                loads=[] if sender is worker else [plan],
            )
            sender.connector.bind_connector_metadata(sender_metadata)
            sender.connector.wait_for_save()
            for req in batch:
                sender.scheduler.block_manager.release_request_blocks(req)
                sender.connector.on_request_released(req)
                req.status = RequestStatus.WAITING_FOR_KV
            self.send_task(worker, Task.ADD, batch, receiver_metadata)
