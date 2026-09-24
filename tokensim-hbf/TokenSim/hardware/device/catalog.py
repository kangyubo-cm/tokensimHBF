"""Alias-aware collection of :class:`DeviceSpec`."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

from TokenSim.errors import ConfigurationError
from TokenSim.hardware._yaml import load_yaml_mapping
from TokenSim.hardware.device.derive import derive_device_mapping, override_device_id
from TokenSim.hardware.device.spec import DeviceSpec


class DeviceCatalog:
    """Alias-aware collection of :class:`DeviceSpec`."""

    def __init__(self, devices: Iterable[DeviceSpec] = (), links: Any = None) -> None:
        self._devices: dict[str, DeviceSpec] = {}
        self._index: dict[str, str] = {}
        # Link catalog used to resolve memory tiers attached through a link.
        self.links = links
        for device in devices:
            self.add(device)

    def set_links(self, links: Any) -> None:
        self.links = links
        for device in self._devices.values():
            self._resolve(device)

    def _resolve(self, device: DeviceSpec) -> None:
        if self.links is None:
            return
        for tier in device.memory_tiers.values():
            tier.resolve_link(self.links)

    def add(self, device: DeviceSpec) -> None:
        if device.device_id in self._devices:
            raise ConfigurationError(f"duplicate device_id {device.device_id!r}")
        self._resolve(device)
        self._devices[device.device_id] = device
        for name in device.names:
            key = _alias_key(name)
            existing = self._index.get(key)
            if existing is not None and existing != device.device_id:
                raise ConfigurationError(
                    f"device alias {name!r} is claimed by both {existing!r} and {device.device_id!r}"
                )
            self._index[key] = device.device_id

    @classmethod
    def load(cls, directory: str | Path, links: Any = None) -> "DeviceCatalog":
        directory = Path(directory)
        if not directory.is_dir():
            raise ConfigurationError(f"device catalog directory not found: {directory}")
        catalog = cls(links=links)
        derived: list[tuple[Path, dict[str, Any]]] = []
        for path in sorted(directory.glob("*.yaml")):
            raw = load_yaml_mapping(path)
            if raw.get("base_device"):
                derived.append((path, raw))
            else:
                catalog.add(DeviceSpec.from_mapping(raw, context=str(path)))
        # Derived devices may build on each other; resolve until no progress.
        while derived:
            pending = []
            for path, raw in derived:
                if str(raw["base_device"]) in catalog:
                    overrides = {k: v for k, v in raw.items() if k not in ("base_device", "schema_version")}
                    catalog.derive(str(raw["base_device"]), overrides, device_id=str(raw.get("device_id") or ""))
                else:
                    pending.append((path, raw))
            if len(pending) == len(derived):
                missing = {str(raw["base_device"]) for _, raw in pending}
                raise ConfigurationError(
                    f"derived devices {[str(p) for p, _ in pending]} reference unknown base devices {sorted(missing)}"
                )
            derived = pending
        if not catalog:
            raise ConfigurationError(f"device catalog {directory} has no *.yaml entries")
        return catalog

    def derive(
        self,
        base: str,
        overrides: Mapping[str, Any],
        *,
        device_id: str = "",
    ) -> DeviceSpec:
        """Register (once) and return ``base`` with ``overrides`` applied.

        Without an explicit ``device_id`` the id is ``<base>+<hash>`` of the
        overrides, so identical inline overrides share one device.
        """
        base_spec = self.get(base)
        if not base_spec.raw:
            raise ConfigurationError(
                f"device {base_spec.device_id!r} was not loaded from a mapping and cannot be derived"
            )
        device_id = device_id or override_device_id(base_spec.device_id, overrides)
        if device_id in self._devices:
            existing = self._devices[device_id]
            if existing.base_device_id != base_spec.device_id:
                raise ConfigurationError(f"device_id {device_id!r} already names a different device")
            return existing
        raw = derive_device_mapping(
            base_spec.raw,
            overrides,
            base_device_id=base_spec.device_id,
            device_id=device_id,
        )
        spec = DeviceSpec.from_mapping(raw, context=f"device {device_id!r} (derived from {base_spec.device_id!r})")
        self.add(spec)
        return spec

    def get(self, name: str) -> DeviceSpec:
        device_id = self._index.get(_alias_key(name))
        if device_id is None:
            raise ConfigurationError(
                f"unknown hardware {name!r}; known devices: {sorted(self._devices)}"
            )
        return self._devices[device_id]

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and _alias_key(name) in self._index

    def __len__(self) -> int:
        return len(self._devices)

    def __iter__(self):
        return iter(self._devices.values())

    @property
    def device_ids(self) -> list[str]:
        return sorted(self._devices)


def _alias_key(name: str) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())
