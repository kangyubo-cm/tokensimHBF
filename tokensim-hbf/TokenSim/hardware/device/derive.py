"""Derived devices: a catalog device with some fields replaced.

A derived device is written either as a catalog YAML with ``base_device: <id>``
or inline in a cluster worker group as ``hardware_overrides``. Both build the
same mapping: the base device's YAML deep-merged with the overrides, then
parsed by :meth:`DeviceSpec.from_mapping`. This is how memory-system variants
(e.g. an H100 whose HBM is replaced by GDDR7) are expressed without new code.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Mapping

from TokenSim.errors import ConfigurationError

# Provenance attached to bare numbers given as overrides.
OVERRIDE_SOURCE_ID = "override"

# Identity fields are never inherited from the base device: aliases would
# collide in the catalog and the display name would mislabel results.
_NOT_INHERITED = ("device_id", "display_name", "aliases", "base_device", "derived_overrides")


def derive_device_mapping(
    base_raw: Mapping[str, Any],
    overrides: Mapping[str, Any],
    *,
    base_device_id: str,
    device_id: str,
) -> dict[str, Any]:
    """Return the raw device mapping of ``base_raw`` with ``overrides`` applied."""
    if not isinstance(overrides, Mapping):
        raise ConfigurationError(f"device {device_id!r}: overrides must be a mapping")
    if overrides.get("family") not in (None, base_raw.get("family", "generic")):
        raise ConfigurationError(
            f"device {device_id!r}: a derived device keeps the family of {base_device_id!r}"
        )
    merged = {k: copy.deepcopy(v) for k, v in base_raw.items() if k not in _NOT_INHERITED}
    body = {k: v for k, v in overrides.items() if k not in _NOT_INHERITED}
    _merge_into(merged, body)
    merged["device_id"] = device_id
    merged["display_name"] = str(
        overrides.get("display_name") or f"{base_raw.get('display_name', base_device_id)} [{device_id}]"
    )
    merged["aliases"] = list(overrides.get("aliases", []))
    merged["base_device"] = base_device_id
    merged["derived_overrides"] = copy.deepcopy(dict(body))
    sources = dict(merged.get("sources") or {})
    sources.setdefault(
        OVERRIDE_SOURCE_ID,
        {"grade": "D", "reference": f"override of {base_device_id}", "notes": "value set by a derived device"},
    )
    merged["sources"] = sources
    return merged


def override_device_id(base_device_id: str, overrides: Mapping[str, Any]) -> str:
    """Stable id for an inline (cluster-level) override of ``base_device_id``."""
    digest = hashlib.sha1(json.dumps(overrides, sort_keys=True, default=str).encode()).hexdigest()[:8]
    return f"{base_device_id}+{digest}"


# Fields that hold a sourced value ({value, source_id}); a bare number given
# for one of them in overrides is wrapped with the override provenance.
_SOURCED_KEYS = {"capacity_bytes", "bandwidth_bytes_per_s", "reserved_bytes", "step_overhead_us"}


def _merge_into(target: dict[str, Any], overrides: Mapping[str, Any], parent: str = "") -> None:
    for key, value in overrides.items():
        current = target.get(key)
        sourced_field = key in _SOURCED_KEYS or parent == "peak_compute"
        if key == "sources" and isinstance(current, Mapping) and isinstance(value, Mapping):
            target[key] = {**current, **copy.deepcopy(dict(value))}
        elif (_is_sourced(current) or sourced_field) and isinstance(value, (int, float)) and not isinstance(value, bool):
            # A bare number replacing a sourced value is tagged as an override.
            target[key] = {"value": value, "source_id": OVERRIDE_SOURCE_ID, "grade": "D"}
        elif isinstance(value, Mapping) and not _is_sourced(value):
            merged = dict(current) if isinstance(current, Mapping) else {}
            _merge_into(merged, value, parent=key)
            target[key] = merged
        else:
            # Sourced values ({value, source_id}) are replaced whole so that a
            # new number never inherits the base device's provenance.
            value = copy.deepcopy(value)
            if _is_sourced(value) and "source_id" not in value:
                value = {**value, "source_id": OVERRIDE_SOURCE_ID, "grade": value.get("grade", "D")}
            target[key] = value


def _is_sourced(value: Any) -> bool:
    return isinstance(value, Mapping) and "value" in value
