"""NAND page, queue, link and finite-cache conservation checks."""

from __future__ import annotations

import unittest
import random
import sys

import numpy as np

from TokenSim.errors import ConfigurationError
from TokenSim.hardware.memory_fabric import (
    FiniteLRUCache, IdleWaveTemplatePool, MemoryFabric, PagedMedia, SerialResource,
)


def _fabric(stacks: int = 2, slot_bytes: int | None = None) -> MemoryFabric:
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
        staging_buffer_bytes_per_slot=slot_bytes,
    )


class MemoryFabricTest(unittest.TestCase):
    def test_idle_template_charge_covers_plane_views_and_reservations(self):
        def deep_payload_size(value, seen):
            if id(value) in seen:
                return 0
            seen.add(id(value))
            shallow = sys.getsizeof(value)
            if isinstance(value, np.ndarray):
                return max(shallow, value.nbytes + 128)
            if isinstance(value, dict):
                return shallow + sum(
                    deep_payload_size(key, seen) + deep_payload_size(item, seen)
                    for key, item in value.items()
                )
            if isinstance(value, (tuple, list)):
                return shallow + sum(deep_payload_size(item, seen) for item in value)
            if hasattr(value, "__dict__"):
                return shallow + deep_payload_size(vars(value), seen)
            return shallow

        for request_count in (1, 8, 64):
            with self.subTest(request_count=request_count):
                pool = IdleWaveTemplatePool(max_bytes=1 << 29)
                fabric = _fabric(stacks=8)
                fabric.bind_shared_idle_templates(pool)
                fabric.transfer_many([
                    (index % 8, "read", 2 << 20, 0.0)
                    for index in range(request_count)
                ], aggregate=True)
                template, charged = next(iter(pool._items.values()))
                self.assertEqual(charged, pool.used_bytes)
                self.assertGreaterEqual(charged, deep_payload_size(template, set()))

    def test_shared_idle_templates_keep_rank_state_and_structure_isolated(self):
        pool = IdleWaveTemplatePool(max_entries=2, max_bytes=1 << 20)
        first_rank, second_rank = _fabric(), _fabric()
        first_ref, second_ref = _fabric(), _fabric()
        first_rank.bind_shared_idle_templates(pool)
        second_rank.bind_shared_idle_templates(pool)
        wave = [(0, "read", 8 << 20, 0.0), (1, "read", 8 << 20, 0.0)]

        def compare(actual, reference):
            self.assertEqual(len(actual), len(reference))
            for fast, slow in zip(actual, reference):
                expected = MemoryFabric._aggregate_transfer(slow)
                self.assertAlmostEqual(fast.completion_s, expected.completion_s, places=11)
                self.assertEqual((fast.logical_bytes, fast.physical_media_bytes,
                                  fast.page_count),
                                 (expected.logical_bytes, expected.physical_media_bytes,
                                  expected.page_count))
                self.assertEqual(fast.reservations, expected.reservations)

        compare(first_rank.transfer_many(wave, aggregate=True),
                first_ref.transfer_many(wave))
        compare(second_rank.transfer_many(wave, aggregate=True),
                second_ref.transfer_many(wave))
        self.assertEqual(first_rank.template_miss_count, 1)
        self.assertEqual(second_rank.template_hit_count, 1)
        self.assertIsNot(first_rank.media[0].plane_available_s,
                         second_rank.media[0].plane_available_s)
        for actual, expected in ((first_rank, first_ref),
                                 (second_rank, second_ref)):
            for name, resource in actual._resources().items():
                other = expected._resources()[name]
                self.assertEqual((resource.available_s, resource.last_ready_s,
                                  resource.busy_s, resource.queue_wait_s,
                                  resource.logical_bytes, resource.physical_bytes,
                                  resource.reservations),
                                 (other.available_s, other.last_ready_s,
                                  other.busy_s, other.queue_wait_s,
                                  other.logical_bytes, other.physical_bytes,
                                  other.reservations))
            for media, other in zip(actual.media, expected.media):
                self.assertEqual(media.next_plane, other.next_plane)
                self.assertTrue((media.plane_available_s == other.plane_available_s).all())
                self.assertTrue((media.plane_busy_s == other.plane_busy_s).all())

        busy = max(resource.available_s for resource in second_ref._resources().values()) + 0.001
        second_rank.primary_access(busy, read_bytes=8 << 20)
        second_ref.primary_access(busy, read_bytes=8 << 20)
        contested = [(0, "read", 8 << 20, busy), (1, "read", 8 << 20, busy)]
        compare(second_rank.transfer_many(contested, aggregate=True),
                second_ref.transfer_many(contested))
        self.assertGreater(second_rank.template_busy_fallback_count, 0)

        different_input, different_input_ref = _fabric(), _fabric()
        different_input.bind_shared_idle_templates(pool)
        short_wave = [(0, "read", 4 << 20, 0.0)]
        compare(different_input.transfer_many(short_wave, aggregate=True),
                different_input_ref.transfer_many(short_wave))
        self.assertEqual((different_input.template_hit_count,
                          different_input.template_miss_count), (0, 1))

        different = _fabric(slot_bytes=2 << 20)
        different.bind_shared_idle_templates(pool)
        different.transfer_many(wave, aggregate=True)
        self.assertEqual(different.template_hit_count, 0)
        self.assertEqual(different.template_miss_count, 1)
        variations = (
            lambda fabric: setattr(fabric.media[0], "read_page_latency_s", 5e-6),
            lambda fabric: setattr(fabric.link_read[0], "bandwidth_bytes_per_s", 256e9),
            lambda fabric: setattr(fabric, "pipeline_chunk_bytes", 512 << 10),
            lambda fabric: setattr(fabric, "primary_bus", fabric.shared_entry),
        )
        for change in variations:
            alternate, detailed = _fabric(), _fabric()
            change(alternate)
            change(detailed)
            alternate.bind_shared_idle_templates(pool)
            self.assertNotEqual(alternate._shared_idle_structure_id,
                                first_rank._shared_idle_structure_id)
            compare(alternate.transfer_many(wave, aggregate=True),
                    detailed.transfer_many(wave))
            self.assertEqual((alternate.template_hit_count,
                              alternate.template_miss_count), (0, 1))
        self.assertLessEqual(pool.used_bytes, pool.max_bytes)
        self.assertLessEqual(len(pool._items), pool.max_entries)
        tiny_pool = IdleWaveTemplatePool(max_entries=4, max_bytes=1024)
        tiny = _fabric()
        tiny.bind_shared_idle_templates(tiny_pool)
        tiny.transfer_many(wave, aggregate=True)
        self.assertEqual(tiny_pool.used_bytes, 0)
        self.assertEqual(len(tiny_pool._items), 0)

    def test_vectorized_plane_queue_matches_scalar_recurrence(self):
        medium = PagedMedia("compare", 4096, 64, 488e9, 27.2e9, 4e-6, 75e-6)
        available = [0.0] * 64
        busy = [0.0] * 64
        next_plane = 0
        rng = random.Random(0)
        ready = 0.0
        for _ in range(100):
            ready += rng.random() * 2e-6
            pages = rng.randrange(1, 130)
            direction = rng.choice(("read", "write"))
            explicit = rng.choice((None, rng.randrange(64)))
            first = next_plane if explicit is None else explicit
            if explicit is None:
                next_plane = (next_plane + pages) % 64
            page_latency = 4e-6 if direction == "read" else 75e-6
            starts, ends = [], []
            for offset in range(min(pages, 64)):
                count = 1 + (pages - offset - 1) // 64
                plane = (first + offset) % 64
                start = max(ready, available[plane])
                end = start + count * page_latency
                available[plane] = end
                busy[plane] += count * page_latency
                starts.append(start)
                ends.append(end)
            got = medium.reserve_plane(ready, pages * 4096, direction, plane_start=explicit)
            self.assertAlmostEqual(got.start_s, min(starts), places=12)
            self.assertAlmostEqual(got.end_s, max(ends), places=12)
        self.assertEqual(medium.next_plane, next_plane)
        for actual, expected in zip(medium.plane_available_s, available):
            self.assertAlmostEqual(actual, expected, places=12)
        for actual, expected in zip(medium.plane_busy_s, busy):
            self.assertAlmostEqual(actual, expected, places=12)

    def test_small_read_charges_one_physical_page(self):
        fabric = _fabric(1)
        transfer = fabric.transfer(stack=0, direction="read", logical_bytes=64, ready_s=0)
        self.assertEqual(transfer.physical_media_bytes, 4096)
        self.assertEqual(transfer.page_count, 1)
        self.assertEqual(transfer.read_amplification, 64)
        self.assertEqual([r.physical_bytes for r in transfer.reservations], [4096, 4096, 64, 64])
        self.assertAlmostEqual(transfer.reservations[0].busy_s, 4e-6)
        self.assertGreaterEqual(transfer.reservations[1].start_s, transfer.reservations[0].end_s)
        self.assertGreaterEqual(transfer.completion_s, 4e-6)

    def test_sparse_page_override_preserves_logical_link_bytes(self):
        fabric = _fabric(1)
        transfer = fabric.transfer(stack=0, direction="read", logical_bytes=64,
                                   physical_media_bytes=8192, ready_s=0)
        self.assertEqual(transfer.physical_media_bytes, 8192)
        self.assertEqual(transfer.page_count, 2)
        self.assertEqual([r.physical_bytes for r in transfer.reservations],
                         [8192, 8192, 64, 64])
        split = _fabric(1).transfer(stack=0, direction="read", logical_bytes=1 << 20,
                                   physical_media_bytes=2 << 20, ready_s=0)
        self.assertEqual((split.logical_bytes, split.physical_media_bytes),
                         (1 << 20, 2 << 20))
        self.assertEqual([r.physical_bytes for r in split.reservations
                          if r.resource.endswith(":planes")], [1 << 20, 1 << 20])

    def test_real_oversize_physical_chunks_split_without_losing_bytes(self):
        for physical in (1056768, 1232896, 1302528, 1835008):
            for direction in ("read", "write"):
                fabric = _fabric(1, slot_bytes=1 << 20)
                transfer = fabric.transfer_many([
                    (0, direction, 1 << 20, 0.0, 0, physical, "scatter_pages")
                ])[0]
                self.assertEqual(transfer.logical_bytes, 1 << 20)
                self.assertEqual(transfer.physical_media_bytes, physical)
                media = [x for x in transfer.reservations if x.resource.endswith(":planes")]
                self.assertEqual(sum(x.physical_bytes for x in media), physical)
                self.assertTrue(all(0 < x.physical_bytes <= 1 << 20 for x in media))
                self.assertTrue(all(x.end_s >= x.start_s for x in transfer.reservations))

    def test_tail_chunk_keeps_its_required_page(self):
        # Proportional rounding used to give the first 1MiB chunk the last
        # 4KiB page, leaving the one-byte tail with zero physical pages.
        logical = (1 << 20) + 1
        physical = (1 << 20) + 4096
        transfer = _fabric(1, slot_bytes=2 << 20).transfer(
            stack=0, direction="read", logical_bytes=logical,
            physical_media_bytes=physical, ready_s=0,
        )
        self.assertEqual(transfer.logical_bytes, logical)
        self.assertEqual(transfer.physical_media_bytes, physical)
        plane_chunks = [r.physical_bytes for r in transfer.reservations
                        if r.resource.endswith(":planes")]
        self.assertEqual(plane_chunks, [1 << 20, 4096])

    def test_formal_embedding_tail_page_counterexample(self):
        # The failed H3 trace used 1MiB+512B of logical embedding rows with
        # 2MiB of unique NAND pages. Reserve every chunk's minimum first.
        transfer = _fabric(1, slot_bytes=2 << 20).transfer(
            stack=0, direction="read", logical_bytes=(1 << 20) + 512,
            physical_media_bytes=2 << 20, ready_s=11.433,
        )
        self.assertEqual(transfer.physical_media_bytes, 2 << 20)
        self.assertEqual(transfer.logical_bytes, (1 << 20) + 512)
        chunks = [r.physical_bytes for r in transfer.reservations
                  if r.resource.endswith(":planes")]
        self.assertEqual(chunks, [510 * 4096, 2 * 4096])

    def test_stack_and_shared_entry_queues_conserve_service(self):
        fabric = _fabric(2)
        first, second = fabric.transfer_many([
            (0, "read", 8 << 20, 0), (1, "read", 8 << 20, 0),
        ])
        self.assertEqual(first.reservations[0].start_s, 0)
        self.assertEqual(second.reservations[0].start_s, 0)
        # Aggregate entry service is serialized, while media planes on two
        # stacks operate concurrently.
        self.assertEqual(fabric.shared_entry.logical_bytes, 16 << 20)
        write = fabric.transfer(stack=0, direction="write", logical_bytes=4096,
                                ready_s=max(first.completion_s, second.completion_s))
        self.assertGreaterEqual(write.reservations[-1].start_s, first.reservations[0].end_s)
        self.assertAlmostEqual(write.reservations[-1].busy_s, 75e-6)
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
        local = fabric.primary_access(remote.completion_s, read_bytes=1 << 20)[0]
        self.assertGreaterEqual(local.start_s, remote.reservations[-1].end_s)

    def test_two_small_reads_on_distinct_planes_overlap(self):
        fabric = _fabric(1)
        first, second = fabric.transfer_many([
            (0, "read", 4096, 0, 0), (0, "read", 4096, 0, 1),
        ])
        self.assertEqual(first.reservations[0].start_s, 0)
        self.assertEqual(second.reservations[0].start_s, 0)
        self.assertAlmostEqual(first.reservations[0].end_s, 4e-6)
        self.assertAlmostEqual(second.reservations[0].end_s, 4e-6)

    def test_two_small_reads_on_one_plane_queue(self):
        fabric = _fabric(1)
        first, second = fabric.transfer_many([
            (0, "read", 4096, 0, 3), (0, "read", 4096, 0, 3),
        ])
        self.assertGreaterEqual(second.reservations[0].start_s,
                                first.reservations[0].end_s)

    def test_one_staging_slot_is_shared_across_transactions(self):
        medium = PagedMedia("hbf", 4096, 512, 488e9, 27.2e9, 4e-6, 75e-6)
        fabric = MemoryFabric(
            media=[medium], link_read_bytes_per_s=512e9,
            link_write_bytes_per_s=512e9, link_latency_s=0,
            shared_entry_bytes_per_s=8e12, pipeline_chunk_bytes=4096,
            staging_slots_per_stack=1,
        )
        first, second = fabric.transfer_many([
            (0, "read", 4096, 0, 0), (0, "read", 4096, 0, 1),
        ])
        self.assertGreaterEqual(second.reservations[0].start_s, first.completion_s)

    def test_slow_upstream_prevents_premature_downstream_service(self):
        read_fabric = MemoryFabric(
            media=[PagedMedia("slow-read", 4096, 512, 1 << 20, 1 << 20, 4e-6, 75e-6)],
            link_read_bytes_per_s=1e12, link_write_bytes_per_s=1e12,
            link_latency_s=0, shared_entry_bytes_per_s=1e12,
            pipeline_chunk_bytes=4096,
        )
        read = read_fabric.transfer(stack=0, direction="read", logical_bytes=1 << 20, ready_s=0)
        link_starts = [r.start_s for r in read.reservations if r.resource.startswith("link-read")]
        self.assertGreaterEqual(min(link_starts), 4e-6 + 4096 / (1 << 20))
        self.assertGreaterEqual(read.completion_s, 1.0)

        write_fabric = MemoryFabric(
            media=[PagedMedia("fast-write", 4096, 512, 1e12, 1e12, 4e-6, 75e-6)],
            link_read_bytes_per_s=1e12, link_write_bytes_per_s=1e12,
            link_latency_s=0, shared_entry_bytes_per_s=1 << 20,
            pipeline_chunk_bytes=4096,
        )
        write = write_fabric.transfer(stack=0, direction="write", logical_bytes=1 << 20, ready_s=0)
        plane_starts = [r.start_s for r in write.reservations if r.resource.endswith(":planes")]
        self.assertGreaterEqual(min(plane_starts), 4096 / (1 << 20))
        self.assertGreaterEqual(max(plane_starts), 0.75)
        self.assertGreaterEqual(write.completion_s, 1.0)

    def test_out_of_order_submission_requires_batch(self):
        channel = SerialResource("test", 1e9)
        channel.reserve(1.0, logical_bytes=4096)
        with self.assertRaisesRegex(ConfigurationError, "transfer_many"):
            channel.reserve(0.0, logical_bytes=4096)
        fabric = _fabric(1)
        later, earlier = fabric.transfer_many([
            (0, "read", 4096, 1.0), (0, "read", 4096, 0.0),
        ])
        self.assertEqual(earlier.reservations[0].start_s, 0.0)
        self.assertGreaterEqual(later.reservations[0].start_s, 1.0)

    def test_chunks_overlap_with_finite_staging(self):
        fabric = _fabric(1)
        transfer = fabric.transfer(stack=0, direction="read", logical_bytes=8 << 20, ready_s=0)
        self.assertEqual(transfer.physical_media_bytes, 8 << 20)
        self.assertEqual(len([r for r in transfer.reservations if r.resource.endswith(":planes")]), 8)
        # Eight 1MiB chunks form a pipeline: total time is shorter than
        # eight complete serial media+link+entry object transfers.
        serial_chunk = 4e-6 + (1 << 20) / 488e9 + (1 << 20) / 512e9 + 0.1e-6 + (1 << 20) / 8e12
        self.assertLess(transfer.completion_s, 8 * serial_chunk)
        self.assertAlmostEqual(fabric.link_read[0].busy_s, (8 << 20) / 512e9)

    def test_idle_wave_template_matches_detailed_and_busy_falls_back(self):
        reference = _fabric(2)
        cached = _fabric(2)

        def compare_state():
            for name, actual in cached._resources().items():
                expected = reference._resources()[name]
                for field in ("available_s", "last_ready_s", "busy_s", "queue_wait_s"):
                    self.assertAlmostEqual(getattr(actual, field), getattr(expected, field), places=11)
                for field in ("logical_bytes", "physical_bytes", "reservations"):
                    self.assertEqual(getattr(actual, field), getattr(expected, field))
            for actual, expected in zip(cached.media, reference.media):
                self.assertEqual(actual.next_plane, expected.next_plane)
                for a, e in zip(actual.plane_available_s, expected.plane_available_s):
                    self.assertAlmostEqual(a, e, places=11)
                for a, e in zip(actual.plane_busy_s, expected.plane_busy_s):
                    self.assertAlmostEqual(a, e, places=11)

        def compare_transfer(ref_transfers, fast_transfers):
            for ref, fast in zip(ref_transfers, fast_transfers):
                self.assertAlmostEqual(ref.completion_s, fast.completion_s, places=11)
                self.assertEqual(ref.physical_media_bytes, fast.physical_media_bytes)
                self.assertEqual(ref.logical_bytes, fast.logical_bytes)
                ref_totals = {}
                for reservation in ref.reservations:
                    key = reservation.resource, reservation.direction
                    values = ref_totals.setdefault(key, [0, 0, 0.0, 0.0])
                    values[0] += reservation.logical_bytes
                    values[1] += reservation.physical_bytes
                    values[2] += reservation.queue_wait_s
                    values[3] += reservation.busy_s
                for summary in fast.reservations:
                    values = ref_totals.pop((summary.resource, summary.direction))
                    self.assertEqual((summary.logical_bytes, summary.physical_bytes), tuple(values[:2]))
                    self.assertAlmostEqual(summary.queue_wait_s, values[2], places=11)
                    self.assertAlmostEqual(summary.busy_s, values[3], places=11)
                self.assertFalse(ref_totals)

        first = [(0, "read", 8 << 20, 0.0), (1, "read", 8 << 20, 0.0)]
        compare_transfer(reference.transfer_many(first), cached.transfer_many(first, aggregate=True))
        compare_state()
        self.assertEqual(cached.template_miss_count, 1)

        # A tiny intervening page advances stack 0's physical-plane cursor;
        # the cached relative wave must rotate to match the exact slow path.
        gap = max(resource.available_s for resource in reference._resources().values()) + 0.001
        compare_transfer(
            [reference.transfer(stack=0, direction="read", logical_bytes=4096, ready_s=gap)],
            [cached.transfer(stack=0, direction="read", logical_bytes=4096,
                             ready_s=gap, aggregate=True)],
        )
        compare_state()
        second_ready = max(resource.available_s for resource in reference._resources().values()) + 0.001
        second = [(0, "read", 8 << 20, second_ready), (1, "read", 8 << 20, second_ready)]
        compare_transfer(reference.transfer_many(second), cached.transfer_many(second, aggregate=True))
        compare_state()
        self.assertEqual(cached.template_hit_count, 1)

        # A local access occupies the shared GPU entry at the same ready time;
        # an otherwise matching wave must use the detailed contention path.
        busy_ready = max(resource.available_s for resource in reference._resources().values()) + 0.001
        reference.primary_access(busy_ready, read_bytes=8 << 20)
        cached.primary_access(busy_ready, read_bytes=8 << 20)
        third = [(0, "read", 8 << 20, busy_ready), (1, "read", 8 << 20, busy_ready)]
        compare_transfer(reference.transfer_many(third), cached.transfer_many(third, aggregate=True))
        compare_state()
        self.assertGreaterEqual(cached.template_busy_fallback_count, 1)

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
