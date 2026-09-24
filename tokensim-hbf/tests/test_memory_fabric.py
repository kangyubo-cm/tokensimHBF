"""NAND page, queue, link and finite-cache conservation checks."""

from __future__ import annotations

import unittest

from TokenSim.hardware.memory_fabric import FiniteLRUCache, MemoryFabric, PagedMedia


def _fabric(stacks: int = 2) -> MemoryFabric:
    return MemoryFabric(
        media=[PagedMedia(
            f"hbf-{i}", page_bytes=4096, planes=512,
            read_bandwidth_bytes_per_s=488e9,
            write_bandwidth_bytes_per_s=27.2e9,
            read_page_latency_s=4e-6, write_page_latency_s=75e-6,
        ) for i in range(stacks)],
        link_read_bytes_per_s=512e9, link_write_bytes_per_s=512e9,
        link_latency_s=0.1e-6, shared_entry_bytes_per_s=8e12,
        primary_bus_bytes_per_s=8e12,
    )


class MemoryFabricTest(unittest.TestCase):
    def test_small_read_charges_one_physical_page(self):
        fabric = _fabric(1)
        transfer = fabric.transfer(stack=0, direction="read", logical_bytes=64, ready_s=0)
        self.assertEqual(transfer.physical_media_bytes, 4096)
        self.assertEqual(transfer.page_count, 1)
        self.assertEqual(transfer.read_amplification, 64)
        self.assertEqual([r.physical_bytes for r in transfer.reservations], [4096, 64, 64])
        self.assertAlmostEqual(transfer.reservations[0].busy_s, 4e-6)
        self.assertGreaterEqual(transfer.completion_s, 4e-6)

    def test_stack_and_shared_entry_queues_conserve_service(self):
        fabric = _fabric(2)
        first = fabric.transfer(stack=0, direction="read", logical_bytes=8 << 20, ready_s=0)
        second = fabric.transfer(stack=1, direction="read", logical_bytes=8 << 20, ready_s=0)
        self.assertEqual(first.reservations[0].start_s, 0)
        self.assertEqual(second.reservations[0].start_s, 0)
        self.assertGreaterEqual(second.reservations[-1].start_s, first.reservations[-1].end_s)
        write = fabric.transfer(stack=0, direction="write", logical_bytes=4096, ready_s=0)
        self.assertGreaterEqual(write.reservations[-1].start_s, first.reservations[0].end_s)
        self.assertGreaterEqual(write.reservations[-1].busy_s, 75e-6)
        self.assertEqual(fabric.media[0].shared_read_write_channel.physical_bytes,
                         first.physical_media_bytes + write.physical_media_bytes)

    def test_hbm_reads_and_writes_share_one_bus(self):
        fabric = _fabric(1)
        read, write = fabric.primary_access(0, read_bytes=8_000_000_000,
                                             write_bytes=8_000_000_000)
        self.assertGreaterEqual(write.start_s, read.end_s)
        self.assertAlmostEqual(write.end_s, 16_000_000_000 / 8e12)
        self.assertEqual(fabric.primary_bus.physical_bytes, 16_000_000_000)

    def test_remote_fill_and_hbm_read_share_gpu_entry(self):
        medium = PagedMedia("hbf", 4096, 512, 488e9, 27.2e9, 4e-6, 75e-6)
        fabric = MemoryFabric(
            media=[medium], link_read_bytes_per_s=512e9,
            link_write_bytes_per_s=512e9, link_latency_s=0.1e-6,
            shared_entry_bytes_per_s=8e12, primary_bus_bytes_per_s=8e12,
            share_primary_entry=True,
        )
        self.assertIs(fabric.primary_bus, fabric.shared_entry)
        remote = fabric.transfer(stack=0, direction="read", logical_bytes=1 << 20, ready_s=0)
        local = fabric.primary_access(0, read_bytes=1 << 20)[0]
        self.assertGreaterEqual(local.start_s, remote.reservations[-1].end_s)

    def test_bounded_cache_emits_dirty_eviction(self):
        cache = FiniteLRUCache(8192)
        self.assertEqual(cache.insert("state-0", 4096, dirty=True), ())
        cache.insert("weight-0", 4096)
        self.assertTrue(cache.touch("state-0"))
        evicted = cache.insert("weight-1", 4096)
        self.assertEqual([entry.key for entry in evicted], ["weight-0"])
        evicted = cache.shrink(4096)
        self.assertEqual([entry.key for entry in evicted], ["state-0"])
        self.assertTrue(evicted[0].dirty)
        self.assertEqual(cache.dirty_evictions, 1)
        self.assertLessEqual(cache.occupancy_bytes, cache.capacity_bytes)


if __name__ == "__main__":
    unittest.main()
