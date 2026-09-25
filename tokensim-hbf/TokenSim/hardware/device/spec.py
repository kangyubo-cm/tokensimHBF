"""DeviceSpec — the full specification of a single accelerator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from TokenSim.errors import ConfigurationError
from TokenSim.hardware._yaml import positive_number, require
from TokenSim.hardware.device.dtypes import COMPUTE_PIPE_FALLBACKS, compute_dtype, normalize_dtype
from TokenSim.hardware.device.sourced_value import EVIDENCE_GRADES, SourcedValue

DEFAULT_ANALYTICAL_PARAMETERS: dict[str, dict[str, float]] = {
    # Fraction of peak throughput a well-tuned kernel reaches at large shapes,
    # bandwidth efficiency for streaming kernels, a per-kernel launch cost and
    # the software launch cost of one collective. These are project defaults
    # (grade D) until a device YAML overrides them with sourced values or a
    # calibration replaces them.
    "nvidia_gpu": {
        "gemm_mfu": 0.70,
        "attention_mfu": 0.45,
        "moe_mfu": 0.50,
        "memory_efficiency": 0.85,
        "elementwise_memory_efficiency": 0.70,
        "kernel_launch_us": 4.0,
        "collective_launch_us": 8.0,
        "gemm_small_m_knee": 64.0,
        # Grade-D fused W4A16 fragment workspace. Device YAML may override
        # it; INT4 weight-only paths consume a fresh fragment in every
        # internal token tile instead of retaining decoded experts forever.
        "w4a16_dequant_workspace_bytes_per_stack": float(2 << 20),
    },
    "groq_tsp": {
        "gemm_mfu": 0.80,
        "attention_mfu": 0.60,
        "moe_mfu": 0.70,
        "memory_efficiency": 0.90,
        "elementwise_memory_efficiency": 0.90,
        "kernel_launch_us": 0.2,
        "collective_launch_us": 0.5,
        "gemm_small_m_knee": 1.0,
    },
    "generic": {
        "gemm_mfu": 0.60,
        "attention_mfu": 0.40,
        "moe_mfu": 0.40,
        "memory_efficiency": 0.80,
        "elementwise_memory_efficiency": 0.60,
        "kernel_launch_us": 5.0,
        "collective_launch_us": 10.0,
        "gemm_small_m_knee": 64.0,
    },
}

SUPPORTED_FAMILIES = tuple(DEFAULT_ANALYTICAL_PARAMETERS)

# Device memory is the "primary" tier (``memory:``). ``memory_tiers:`` adds
# further on-package or attached tiers (e.g. HBF next to HBM, LPDDR behind a
# C2C link) and ``placement:`` says which tier holds each tensor class.
PRIMARY_TIER = "primary"
TENSOR_CLASSES = ("weights", "kv_cache", "linear_state")


@dataclass(frozen=True)
class MemoryTier:
    """An extra memory tier of a device and how it is attached.

    ``capacity_bytes`` / ``bandwidth_bytes_per_s`` describe the tier itself
    (media). ``link`` names a link class (``data/topologies/links.yaml``) the
    tier sits behind (PCIe, CXL, C2C, NVLink...); without one it is on the
    package. ``links`` parallel links attach it; ``shared_by`` devices share
    the tier, splitting its capacity and bandwidth; ``access_latency_us`` is
    the media access latency added once per operator that reads the tier.
    """

    name: str
    kind: str
    capacity_bytes: SourcedValue
    bandwidth_bytes_per_s: SourcedValue
    link: str | None = None
    links: int = 1
    shared_by: int = 1
    access_latency_us: float = 0.0
    # Filled from the link catalog (or given explicitly as link_bandwidth_bytes_per_s).
    link_bandwidth_bytes_per_s: float | None = None
    link_latency_us: float = 0.0

    @property
    def effective_bandwidth(self) -> float:
        """Bandwidth one device sees: min(media, attach links), split among sharers."""
        bandwidth = self.bandwidth_bytes_per_s.value
        if self.link_bandwidth_bytes_per_s is not None:
            bandwidth = min(bandwidth, self.link_bandwidth_bytes_per_s * self.links)
        return bandwidth / self.shared_by

    @property
    def effective_capacity(self) -> float:
        return self.capacity_bytes.value / self.shared_by

    @property
    def latency_us(self) -> float:
        return self.access_latency_us + self.link_latency_us

    def resolve_link(self, links: Any) -> None:
        """Take the attach bandwidth/latency of ``link`` from a link catalog."""
        if self.link is None or self.link_bandwidth_bytes_per_s is not None:
            return
        if self.link not in links:
            raise ConfigurationError(f"memory tier {self.name!r}: unknown link {self.link!r}")
        link = links.get(self.link)
        object.__setattr__(self, "link_bandwidth_bytes_per_s", float(link.bandwidth_per_direction_bytes_per_s))
        object.__setattr__(self, "link_latency_us", float(link.latency_us))

    @classmethod
    def from_mapping(cls, name: str, raw: Mapping[str, Any], context: str) -> "MemoryTier":
        if not isinstance(raw, Mapping):
            raise ConfigurationError(f"{context}: memory_tiers.{name} must be a mapping")
        attach = raw.get("attach") or {}
        if not isinstance(attach, Mapping):
            raise ConfigurationError(f"{context}: memory_tiers.{name}.attach must be a mapping")
        links = int(attach.get("links", 1))
        shared_by = int(attach.get("shared_by", 1))
        if links < 1 or shared_by < 1:
            raise ConfigurationError(f"{context}: memory_tiers.{name}.attach links/shared_by must be >= 1")
        explicit_link_bw = attach.get("link_bandwidth_bytes_per_s")
        return cls(
            name=name,
            kind=str(raw.get("kind", name)),
            link=str(attach["link"]) if attach.get("link") else None,
            links=links,
            shared_by=shared_by,
            access_latency_us=float(raw.get("access_latency_us", 0.0)),
            link_bandwidth_bytes_per_s=float(explicit_link_bw) if explicit_link_bw is not None else None,
            link_latency_us=float(attach.get("link_latency_us", 0.0)),
            capacity_bytes=SourcedValue.parse(
                require(raw, "capacity_bytes", context), f"memory_tiers.{name}.capacity_bytes", context
            ),
            bandwidth_bytes_per_s=SourcedValue.parse(
                require(raw, "bandwidth_bytes_per_s", context),
                f"memory_tiers.{name}.bandwidth_bytes_per_s",
                context,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "capacity_bytes": self.capacity_bytes.value,
            "bandwidth_bytes_per_s": self.bandwidth_bytes_per_s.value,
            "link": self.link,
            "links": self.links,
            "shared_by": self.shared_by,
            "access_latency_us": self.access_latency_us,
            "effective_capacity_bytes": self.effective_capacity,
            "effective_bandwidth_bytes_per_s": self.effective_bandwidth,
        }

# Keys inside a YAML ``analytical:`` block that describe provenance rather
# than a parameter value.
_ANALYTICAL_META_KEYS = ("source_id", "grade", "notes")
DEFAULT_ANALYTICAL_SOURCE = "assumption:family-defaults"


@dataclass(frozen=True)
class DeviceSpec:
    device_id: str
    family: str
    display_name: str
    aliases: tuple[str, ...]
    peak_compute: Mapping[str, SourcedValue]
    memory_kind: str
    memory_capacity_bytes: SourcedValue
    memory_bandwidth_bytes_per_s: SourcedValue
    scale_up_link: str | None
    scale_up_ports: int
    host_link: str | None
    step_overhead_us: SourcedValue
    analytical: Mapping[str, float]
    on_chip_memory_bytes: SourcedValue | None = None
    on_chip_bandwidth_bytes_per_s: SourcedValue | None = None
    sources: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    tdp_w: float | None = None
    # Power model (optional, ``power:`` block): board power when the serving
    # engine is up but no step runs, when a step saturates the device, and the
    # roofline utilization at which it saturates (0 = any step draws active_w).
    idle_w: float | None = None
    active_w: float | None = None
    power_saturation: float = 0.0
    extra: Mapping[str, Any] = field(default_factory=dict)
    # Device memory that the serving runtime keeps for itself (NCCL buffers,
    # CUDA context, framework workspace) and that is never available for
    # weights or KV cache.
    memory_reserved_bytes: SourcedValue = field(
        default_factory=lambda: SourcedValue(0.0, "assumption:no-reserved-memory", "D")
    )
    # Provenance of the values in ``analytical`` (family defaults are grade D;
    # a YAML block with ``source_id``/``grade`` upgrades them).
    analytical_source_id: str = DEFAULT_ANALYTICAL_SOURCE
    analytical_grade: str = "D"
    # Set for derived devices (``base_device`` in YAML or cluster-level
    # ``hardware_overrides``): the device they were derived from and the
    # fields that were replaced.
    base_device_id: str | None = None
    derived_overrides: Mapping[str, Any] = field(default_factory=dict)
    # Additional memory tiers and the tier holding each tensor class
    # (unlisted classes stay in the primary tier).
    memory_tiers: Mapping[str, MemoryTier] = field(default_factory=dict)
    placement: Mapping[str, str] = field(default_factory=dict)
    # The mapping this spec was parsed from; used to derive further devices.
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], context: str = "device") -> "DeviceSpec":
        device_id = str(require(raw, "device_id", context))
        context = f"device {device_id!r}"
        if raw.get("schema_version", 1) != 1:
            raise ConfigurationError(f"{context}: unsupported schema_version")
        family = str(raw.get("family", "generic"))
        if family not in SUPPORTED_FAMILIES:
            raise ConfigurationError(
                f"{context}: family must be one of {SUPPORTED_FAMILIES}, got {family!r}"
            )
        peak_raw = require(raw, "peak_compute", context)
        if not isinstance(peak_raw, Mapping) or not peak_raw:
            raise ConfigurationError(f"{context}: peak_compute must be a non-empty mapping")
        peak = {
            normalize_dtype(dtype): SourcedValue.parse(value, f"peak_compute.{dtype}", context)
            for dtype, value in peak_raw.items()
        }
        memory = require(raw, "memory", context)
        if not isinstance(memory, Mapping):
            raise ConfigurationError(f"{context}: memory must be a mapping")
        on_chip = raw.get("on_chip_memory") or {}
        interconnect = raw.get("interconnect") or {}
        analytical = dict(DEFAULT_ANALYTICAL_PARAMETERS[family])
        analytical_raw = raw.get("analytical") or {}
        if not isinstance(analytical_raw, Mapping):
            raise ConfigurationError(f"{context}: analytical must be a mapping")
        analytical_source_id = str(analytical_raw.get("source_id", DEFAULT_ANALYTICAL_SOURCE))
        analytical_grade = str(analytical_raw.get("grade", "D")).upper()
        if analytical_grade not in EVIDENCE_GRADES:
            raise ConfigurationError(f"{context}: analytical.grade must be one of {EVIDENCE_GRADES}")
        for key, value in analytical_raw.items():
            if key in _ANALYTICAL_META_KEYS:
                continue
            try:
                analytical[str(key)] = float(value)
            except (TypeError, ValueError) as exc:
                raise ConfigurationError(f"{context}: analytical.{key} must be numeric") from exc
        sources = {str(k): dict(v) for k, v in (raw.get("sources") or {}).items()}
        if analytical_source_id != DEFAULT_ANALYTICAL_SOURCE and sources and analytical_source_id not in sources:
            raise ConfigurationError(
                f"{context}: analytical.source_id {analytical_source_id!r} is not declared in sources"
            )
        memory_reserved = SourcedValue.parse_optional_zero(
            memory.get("reserved_bytes"),
            "memory.reserved_bytes",
            context,
            default_source="assumption:no-reserved-memory",
        )
        step_overhead = SourcedValue.parse_optional_zero(
            raw.get("step_overhead_us"),
            "step_overhead_us",
            context,
            default_source="assumption:no-step-overhead",
        )
        power = raw.get("power") or {}
        aliases = tuple(str(alias) for alias in raw.get("aliases", []))
        tiers_raw = raw.get("memory_tiers") or {}
        if not isinstance(tiers_raw, Mapping):
            raise ConfigurationError(f"{context}: memory_tiers must be a mapping of tier name to tier")
        memory_tiers = {
            str(name): MemoryTier.from_mapping(str(name), tier, context) for name, tier in tiers_raw.items()
        }
        if PRIMARY_TIER in memory_tiers:
            raise ConfigurationError(f"{context}: {PRIMARY_TIER!r} names the device memory; pick another tier name")
        placement_raw = raw.get("placement") or {}
        if not isinstance(placement_raw, Mapping):
            raise ConfigurationError(f"{context}: placement must be a mapping")
        placement = {}
        for tensor_class, tier in placement_raw.items():
            if tensor_class not in TENSOR_CLASSES:
                raise ConfigurationError(
                    f"{context}: placement key {tensor_class!r} must be one of {TENSOR_CLASSES}"
                )
            if tier != PRIMARY_TIER and tier not in memory_tiers:
                raise ConfigurationError(
                    f"{context}: placement.{tensor_class} names unknown tier {tier!r}; "
                    + f"known: {[PRIMARY_TIER, *memory_tiers]}"
                )
            placement[str(tensor_class)] = str(tier)
        return cls(
            device_id=device_id,
            family=family,
            display_name=str(raw.get("display_name", device_id)),
            aliases=aliases,
            peak_compute=peak,
            memory_kind=str(memory.get("kind", "unknown")),
            memory_capacity_bytes=SourcedValue.parse(
                require(memory, "capacity_bytes", context), "memory.capacity_bytes", context
            ),
            memory_bandwidth_bytes_per_s=SourcedValue.parse(
                require(memory, "bandwidth_bytes_per_s", context),
                "memory.bandwidth_bytes_per_s",
                context,
            ),
            scale_up_link=(
                str(interconnect["scale_up_link"]) if interconnect.get("scale_up_link") else None
            ),
            scale_up_ports=int(interconnect.get("scale_up_ports", 1)),
            host_link=str(interconnect["host_link"]) if interconnect.get("host_link") else None,
            step_overhead_us=step_overhead,
            analytical=analytical,
            on_chip_memory_bytes=(
                SourcedValue.parse(on_chip["capacity_bytes"], "on_chip_memory.capacity_bytes", context)
                if on_chip.get("capacity_bytes")
                else None
            ),
            on_chip_bandwidth_bytes_per_s=(
                SourcedValue.parse(
                    on_chip["bandwidth_bytes_per_s"],
                    "on_chip_memory.bandwidth_bytes_per_s",
                    context,
                )
                if on_chip.get("bandwidth_bytes_per_s")
                else None
            ),
            sources=sources,
            tdp_w=float(power["tdp_w"]) if power.get("tdp_w") is not None else None,
            idle_w=float(power["idle_w"]) if power.get("idle_w") is not None else None,
            active_w=float(power["active_w"]) if power.get("active_w") is not None else None,
            power_saturation=float(power.get("saturation_utilization", 0.0)),
            memory_reserved_bytes=memory_reserved,
            analytical_source_id=analytical_source_id,
            analytical_grade=analytical_grade,
            base_device_id=str(raw["base_device"]) if raw.get("base_device") else None,
            derived_overrides=dict(raw.get("derived_overrides") or {}),
            memory_tiers=memory_tiers,
            placement=placement,
            raw=dict(raw),
            extra={
                str(k): v
                for k, v in raw.items()
                if k
                not in {
                    "schema_version",
                    "device_id",
                    "family",
                    "display_name",
                    "aliases",
                    "peak_compute",
                    "memory",
                    "on_chip_memory",
                    "interconnect",
                    "analytical",
                    "sources",
                    "step_overhead_us",
                    "power",
                    "base_device",
                    "derived_overrides",
                    "memory_tiers",
                    "placement",
                }
            },
        )

    @classmethod
    def simple(
        cls,
        device_id: str,
        *,
        family: str = "generic",
        peak_flops: float = 1e15,
        memory_capacity_bytes: float = 80 * (1 << 30),
        memory_bandwidth_bytes_per_s: float = 2e12,
        scale_up_link: str | None = None,
        host_link: str | None = None,
        step_overhead_us: float = 0.0,
        dtypes: Iterable[str] = ("fp16", "bf16"),
        aliases: Iterable[str] = (),
        analytical: Mapping[str, float] | None = None,
        source_id: str = "test-fixture",
        memory_reserved_bytes: float = 0.0,
    ) -> "DeviceSpec":
        """Build an in-memory device for tests and quick experiments."""
        params = dict(DEFAULT_ANALYTICAL_PARAMETERS.get(family, DEFAULT_ANALYTICAL_PARAMETERS["generic"]))
        params.update(analytical or {})
        return cls(
            device_id=device_id,
            family=family,
            display_name=device_id,
            aliases=tuple(aliases),
            peak_compute={
                normalize_dtype(dtype): SourcedValue(peak_flops, source_id, "D") for dtype in dtypes
            },
            memory_kind="test",
            memory_capacity_bytes=SourcedValue(memory_capacity_bytes, source_id, "D"),
            memory_bandwidth_bytes_per_s=SourcedValue(memory_bandwidth_bytes_per_s, source_id, "D"),
            scale_up_link=scale_up_link,
            scale_up_ports=1,
            host_link=host_link,
            step_overhead_us=SourcedValue(step_overhead_us, source_id, "D"),
            analytical=params,
            memory_reserved_bytes=SourcedValue(memory_reserved_bytes, source_id, "D"),
        )

    # -- queries -----------------------------------------------------------

    def peak_compute_for(self, dtype: str) -> SourcedValue:
        """Peak dense throughput (ops/s) of the pipe a storage dtype runs on."""
        pipe = compute_dtype(dtype)
        if pipe in self.peak_compute:
            return self.peak_compute[pipe]
        for fallback in COMPUTE_PIPE_FALLBACKS.get(pipe, ()):
            if fallback in self.peak_compute:
                return self.peak_compute[fallback]
        raise ConfigurationError(
            f"device {self.device_id!r} has no peak compute for dtype {dtype!r} (pipe {pipe!r})"
        )

    @property
    def usable_memory_bytes(self) -> float:
        """Device memory left for weights and KV cache after runtime reserves."""
        return max(0.0, self.memory_capacity_bytes.value - self.memory_reserved_bytes.value)

    @property
    def weights_resident_on_chip(self) -> bool:
        """True for SRAM-resident architectures (Groq TSP)."""
        return self.family == "groq_tsp"

    @property
    def names(self) -> tuple[str, ...]:
        return (self.device_id, self.display_name, *self.aliases)

    # -- memory tiers ------------------------------------------------------

    def tier_for(self, tensor_class: str) -> str:
        if tensor_class == "linear_state" and tensor_class not in self.placement:
            # Existing tier profiles placed recurrent state with KV. Campaign
            # profiles can now choose a distinct backing tier explicitly.
            return self.placement.get("kv_cache", PRIMARY_TIER)
        return self.placement.get(tensor_class, PRIMARY_TIER)

    def tier_bandwidth(self, tier: str) -> float:
        if tier == PRIMARY_TIER:
            return self.memory_bandwidth_bytes_per_s.value
        return self.memory_tiers[tier].effective_bandwidth

    def tier_capacity(self, tier: str) -> float:
        if tier == PRIMARY_TIER:
            return self.memory_capacity_bytes.value
        return self.memory_tiers[tier].effective_capacity

    def tier_latency_us(self, tier: str) -> float:
        return 0.0 if tier == PRIMARY_TIER else self.memory_tiers[tier].latency_us

    def class_bandwidths(self) -> dict[str, float] | None:
        """Bandwidth serving weights, KV cache and activations; None when all use device memory."""
        if not any(tier != PRIMARY_TIER for tier in self.placement.values()):
            return None
        return {
            "weights": self.tier_bandwidth(self.tier_for("weights")),
            "kv_cache": self.tier_bandwidth(self.tier_for("kv_cache")),
            "linear_state": self.tier_bandwidth(self.tier_for("linear_state")),
            "activations": self.memory_bandwidth_bytes_per_s.value,
        }

    def class_latencies_us(self) -> dict[str, float] | None:
        """Per-operator access latency of the tier holding weights / KV cache."""
        if not any(tier != PRIMARY_TIER for tier in self.placement.values()):
            return None
        return {cls: self.tier_latency_us(self.tier_for(cls)) for cls in TENSOR_CLASSES}

    @property
    def has_power_model(self) -> bool:
        return self.idle_w is not None and (self.active_w is not None or self.tdp_w is not None)

    def step_power_w(self, utilization: float) -> float:
        """Board power during a step whose roofline utilization is ``utilization``."""
        active = self.active_w if self.active_w is not None else float(self.tdp_w)
        if self.power_saturation <= 0:
            return active
        return self.idle_w + (active - self.idle_w) * min(1.0, utilization / self.power_saturation)

    @property
    def interconnect_signature(self) -> tuple[str | None, int, str | None]:
        return (self.scale_up_link, self.scale_up_ports, self.host_link)

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "family": self.family,
            "display_name": self.display_name,
            "peak_compute": {k: v.value for k, v in self.peak_compute.items()},
            "memory_capacity_bytes": self.memory_capacity_bytes.value,
            "memory_bandwidth_bytes_per_s": self.memory_bandwidth_bytes_per_s.value,
            "scale_up_link": self.scale_up_link,
            "host_link": self.host_link,
            "step_overhead_us": self.step_overhead_us.value,
            "memory_reserved_bytes": self.memory_reserved_bytes.value,
            "analytical": dict(self.analytical),
            "analytical_source_id": self.analytical_source_id,
            "analytical_grade": self.analytical_grade,
            "memory_kind": self.memory_kind,
            "memory_tiers": {name: tier.to_dict() for name, tier in self.memory_tiers.items()},
            "placement": {
                **{cls: self.tier_for(cls) for cls in ("weights", "kv_cache")},
                **({"linear_state": self.tier_for("linear_state")}
                   if "linear_state" in self.placement else {}),
            },
            "base_device_id": self.base_device_id,
            "derived_overrides": dict(self.derived_overrides),
        }
