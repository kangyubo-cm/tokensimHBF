"""Bounded host RAM for immutable rank-local service templates.

This is executor storage, not a modeled HBM/HBF/SSD tier. Historical keys and
their exact serialized templates remain available on disk, so the coordinator
sees the same has_local values and the same get/put sequence as before.
"""
from __future__ import annotations

from collections import OrderedDict
import math
import numbers
import os
from pathlib import Path
import pickle
import sqlite3
import tempfile

from TokenSim.hardware.memory_fabric import IdleWaveTemplatePool


def _canonical_key(value):
    # Actual fabric keys contain nested tuples, strings, None and numbers.
    # Preserve dict equality for bool/int/float and NumPy scalar equivalents.
    if isinstance(value, tuple):
        return tuple(_canonical_key(item) for item in value)
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("nonfinite host template identity")
        return int(value) if value.is_integer() else value
    if value is None or isinstance(value, str):
        return value
    raise TypeError("unsupported host template identity: " + type(value).__name__)


class HostTemplateCatalog:
    """Mapping retaining every historical value with a bounded resident cache."""

    def __init__(self, *, max_entries=None, max_bytes=None, root=None):
        if max_entries is None:
            max_entries = int(os.environ.get("TOKENSIM_HOST_TEMPLATE_RESIDENT_ENTRIES", "256"))
        if max_bytes is None:
            max_bytes = int(os.environ.get("TOKENSIM_HOST_TEMPLATE_RESIDENT_BYTES", str(16 << 20)))
        if max_entries < 1 or max_bytes < 1:
            raise ValueError("positive host template bounds required")
        root = Path(root or os.environ.get(
            "TOKENSIM_HOST_TEMPLATE_SPILL_ROOT",
            "/home/kyb/HBFidea/diagnostics/host_template_spill"))
        root.mkdir(parents=True, exist_ok=True)
        self.folder = Path(tempfile.mkdtemp(prefix=f"rank-{os.getpid()}-", dir=root))
        self.path = self.folder / "templates.sqlite3"
        self.db = sqlite3.connect(self.path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA cache_size=-4096")
        self.db.execute("PRAGMA wal_autocheckpoint=256")
        self.db.execute("CREATE TABLE templates (key BLOB PRIMARY KEY, value BLOB NOT NULL)")
        self.db.commit()
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.resident_bytes = 0
        self.hot = OrderedDict()
        self.spills = 0
        self.disk_reads = 0
        self.closed = False

    @staticmethod
    def _key(identity):
        return pickle.dumps(_canonical_key(identity), protocol=4)

    def __contains__(self, identity):
        key = self._key(identity)
        return key in self.hot or self.db.execute(
            "SELECT 1 FROM templates WHERE key=?", (key,)).fetchone() is not None

    def __getitem__(self, identity):
        key = self._key(identity)
        item = self.hot.get(key)
        if item is not None:
            self.hot.move_to_end(key)
            return item[0]
        row = self.db.execute("SELECT value FROM templates WHERE key=?", (key,)).fetchone()
        if row is None:
            raise KeyError(identity)
        template = pickle.loads(row[0])
        # Pickle restores NumPy data exactly but not the read-only flag.
        payload = template[0] if isinstance(template, tuple) else template
        for media in payload["media"]:
            for array in media[2:5]:
                array.flags.writeable = False
        self.disk_reads += 1
        self._admit(key, template, dirty=False)
        return template

    def __setitem__(self, identity, template):
        self._admit(self._key(identity), template, dirty=True)

    def _admit(self, key, template, *, dirty):
        previous = self.hot.pop(key, None)
        if previous is not None:
            self.resident_bytes -= previous[1]
        payload = template[0] if isinstance(template, tuple) else template
        size = IdleWaveTemplatePool._estimate_bytes(payload) + len(key) + 256
        self.hot[key] = (template, size, dirty)
        self.resident_bytes += size
        while (len(self.hot) > self.max_entries
               or self.resident_bytes > self.max_bytes):
            old_key, (old_template, old_size, old_dirty) = self.hot.popitem(last=False)
            self.resident_bytes -= old_size
            if old_dirty:
                self.db.execute("INSERT OR REPLACE INTO templates VALUES (?, ?)",
                                (old_key, pickle.dumps(old_template, protocol=5)))
                self.spills += 1
                if self.spills % 128 == 0:
                    self.db.commit()

    def get(self, identity, default=None):
        try:
            return self[identity]
        except KeyError:
            return default

    def setdefault(self, identity, value):
        if identity in self:
            return self[identity]
        self[identity] = value
        return value

    def update(self, mapping):
        for identity, value in mapping.items():
            self[identity] = value

    def close(self):
        if self.closed:
            return
        # Hot values need not be persisted after actor completion. They are
        # host acceleration data; all scientific streams were written separately.
        self.db.commit()
        self.db.close()
        self.hot.clear()
        self.resident_bytes = 0
        self.closed = True


class HostCatalogKeySet:
    """Exact historical membership on disk, with a bounded encoded-key hot set."""
    def __init__(self, initial=(), *, root=None):
        root = Path(root or os.environ.get("TOKENSIM_HOST_TEMPLATE_SPILL_ROOT",
                    "/home/kyb/HBFidea/diagnostics/host_template_spill"))
        root.mkdir(parents=True, exist_ok=True)
        self.folder = Path(tempfile.mkdtemp(prefix=f"keys-{os.getpid()}-", dir=root))
        self.db = sqlite3.connect(self.folder / "keys.sqlite3")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA cache_size=-512")
        self.db.execute("CREATE TABLE keys (key BLOB PRIMARY KEY)")
        self.db.commit()
        self.hot = OrderedDict()
        self.hot_bytes = 0
        self.writes = 0
        self.update(initial)

    def _remember(self, key):
        if key in self.hot:
            self.hot.move_to_end(key)
            return
        self.hot[key] = None
        self.hot_bytes += len(key) + 128
        while len(self.hot) > 1024 or self.hot_bytes > 4 << 20:
            old, _ = self.hot.popitem(last=False)
            self.hot_bytes -= len(old) + 128

    def __contains__(self, identity):
        key = HostTemplateCatalog._key(identity)
        if key in self.hot:
            self.hot.move_to_end(key)
            return True
        found = self.db.execute("SELECT 1 FROM keys WHERE key=?", (key,)).fetchone() is not None
        if found:
            self._remember(key)
        return found

    def add(self, identity):
        key = HostTemplateCatalog._key(identity)
        self.db.execute("INSERT OR IGNORE INTO keys VALUES (?)", (key,))
        self._remember(key)
        self.writes += 1
        if self.writes % 128 == 0:
            self.db.commit()

    def update(self, identities):
        for identity in identities:
            self.add(identity)

    def close(self):
        self.db.commit()
        self.db.close()
