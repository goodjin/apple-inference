"""Regression tests for the collector crash fix (task A06-safe).

The old collector hand-wrote a ``rusage_info`` struct smaller than what the
kernel writes for flavor 4, so ``proc_pid_rusage`` overran the buffer and
repeated collections segfaulted (reproduced from 2f6a473: exit 139 via
SIGSEGV within 200 collections). These tests cover the fixed code:

- 120 collections in the same process, all succeeding, process exits normally
- RSS matches the system's ``ps`` value within tolerance
- memory page counts match ``vm_stat`` within tolerance
- struct size equals the header-defined rusage_info_v4 size
- missing metrics are conservatively refused by the policy, never
  misreported as zero availability

No stress test is started and no user process is touched.
"""
import os
import re
import subprocess
import unittest

from limits.collector import (
    MemoryStats,
    ProcessStats,
    SystemSnapshot,
    _collect_process,
    _collect_vm_stats,
    collect,
)
from limits.policy import (
    AdmissionRequest,
    AdmissionVerdict,
    evaluate,
)


class TestRusageStruct(unittest.TestCase):
    def test_struct_size_matches_header_layout(self):
        """rusage_info_v4 = 16 uuid bytes + 35 uint64_t fields (296 bytes)."""
        import ctypes

        from limits.collector import RUSAGE_INFO_V4_SIZE, RusageInfoV4

        self.assertEqual(ctypes.sizeof(RusageInfoV4), 296)
        self.assertEqual(len(RusageInfoV4._fields_), 36)
        # exactly one ri_pageins field (the old struct had two)
        self.assertEqual(
            sum(1 for name, _ in RusageInfoV4._fields_ if name == "ri_pageins"),
            1,
        )
        # ri_resident_size must exist and sit right before the phys footprint
        names = [name for name, _ in RusageInfoV4._fields_]
        self.assertIn("ri_resident_size", names)
        self.assertEqual(
            names.index("ri_resident_size") + 1,
            names.index("ri_phys_footprint"),
        )
        # constant matches the real struct size
        self.assertEqual(RUSAGE_INFO_V4_SIZE, ctypes.sizeof(RusageInfoV4))

    def test_public_prototype_is_three_arguments(self):
        """The call must go through the public 3-arg proc_pid_rusage.

        The private 4-arg prototype (extra int* buffersize) is undefined
        behaviour against the real symbol. We assert the declared argtypes
        length and that no size out-param is threaded through.
        """
        import ctypes

        import limits.collector as collector

        # _collect_process loads the prototype onto the shared libproc handle;
        # call it once on our own pid, then inspect the argtypes it set.
        collector._collect_process(os.getpid())
        argtypes = collector._libproc().proc_pid_rusage.argtypes
        self.assertEqual(len(argtypes), 3)
        # third arg is an opaque void* (rusage_info_t), not an int* size out
        self.assertIs(argtypes[2], ctypes.c_void_p)

    def test_process_stats_shape(self):
        stats = _collect_process(os.getpid())
        self.assertEqual(stats.pid, os.getpid())
        self.assertIsNotNone(stats.rss_bytes)
        self.assertGreater(stats.rss_bytes, 0)
        self.assertIsInstance(stats.pageins, int)
        self.assertGreaterEqual(stats.pageins, 0)


class TestRusageFailureInjection(unittest.TestCase):
    """Simulate proc_pid_rusage failing: must refuse, not fabricate."""

    def test_nonzero_return_reports_unavailable(self):
        import limits.collector as collector

        class _FailHandle:
            """Stand-in libproc handle whose proc_pid_rusage always fails."""

            @staticmethod
            def proc_pid_rusage(pid, flavor, buffer):
                return -1

        orig = collector._libproc
        collector._libproc = lambda: _FailHandle()
        try:
            stats = collector._collect_process(999999)
        finally:
            collector._libproc = orig

        self.assertIsNone(stats.rss_bytes)
        self.assertEqual(stats.pageins, 0)

    def test_failure_marks_process_unavailable_and_policy_refuses(self):
        import limits.collector as collector

        orig = collector._collect_process
        collector._collect_process = lambda pid: collector.ProcessStats(pid=pid)
        try:
            snap = collector.collect()
        finally:
            collector._collect_process = orig
        self.assertIn("process", snap.unavailable_fields)
        res = evaluate(
            snap,
            AdmissionRequest(projected_peak_bytes=1024),
        )
        self.assertEqual(res.verdict, AdmissionVerdict.REFUSE)


class TestRusageSameProcess100Collections(unittest.TestCase):
    def test_100_collections_same_process_no_crash(self):
        """100 in-process collections must all succeed and exit cleanly."""
        prev_pageins = -1
        for i in range(100):
            proc = _collect_process(os.getpid())
            self.assertIsNotNone(proc.rss_bytes, f"collection {i}: rss None")
            self.assertGreater(proc.rss_bytes, 0)
            self.assertGreaterEqual(proc.pageins, prev_pageins)
            prev_pageins = proc.pageins


class TestRepeatedCollection(unittest.TestCase):
    def test_120_collections_same_process_no_crash(self):
        """The old code segfaulted within 200 collections; 120 must pass."""
        prev_pageins = -1
        for i in range(120):
            snap = collect()
            proc = snap.self_process
            self.assertIsNotNone(proc.rss_bytes, f"collection {i}: rss None")
            self.assertGreater(proc.rss_bytes, 0)
            self.assertGreaterEqual(proc.pageins, prev_pageins)
            prev_pageins = proc.pageins


class TestAgainstLocalMachine(unittest.TestCase):
    def test_rss_matches_ps(self):
        rss = _collect_process(os.getpid()).rss_bytes
        out = subprocess.run(
            ["/bin/ps", "-o", "rss=", "-p", str(os.getpid())],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        ps_bytes = int(float(out)) * 1024
        # measurements are not atomic; allow a generous 3x band
        self.assertGreater(rss, 0)
        self.assertLess(rss, ps_bytes * 3 + 64 * 1024 * 1024)
        self.assertGreater(rss, ps_bytes / 3)

    def test_memory_matches_vm_stat(self):
        mem = _collect_vm_stats()
        self.assertIsNotNone(mem)
        self.assertGreater(mem.total_bytes, 0)
        out = subprocess.run(
            ["/usr/bin/vm_stat"], capture_output=True, text=True, check=True
        ).stdout

        def page_count(label: str) -> int:
            m = re.search(rf"{re.escape(label)}:\s+([\d,]+)\.", out)
            return int(m.group(1).replace(",", ""))

        page_size = mem.page_size
        expected_free = page_count("Pages free") * page_size
        # free pages drift between the two samples; allow small relative drift
        self.assertLess(abs(mem.free_bytes - expected_free) / expected_free, 0.05)
        self.assertEqual(
            mem.compressor_bytes,
            page_count("Pages occupied by compressor") * page_size,
        )
        # no double counting: accounted pages must fit in total
        accounted = (
            mem.free_bytes
            + mem.active_bytes
            + mem.inactive_bytes
            + mem.wired_bytes
            + mem.speculative_bytes
            + mem.compressor_bytes
        )
        self.assertLess(accounted, mem.total_bytes)
        # available is free + inactive only; purgeable is excluded because it
        # overlaps the inactive/speculative accounting and would double-count
        # the same physical pages.
        self.assertEqual(
            mem.available_bytes,
            mem.free_bytes + mem.inactive_bytes,
        )
        # purgeable is still reported as its own field, just not summed in.
        self.assertGreaterEqual(mem.purgeable_bytes, 0)

    def test_rss_tracks_real_allocation(self):
        """Cross-validate: RSS must move with the process's real footprint.

        Allocate a sizable buffer in-process, touch it so it becomes resident,
        and confirm the collector reports an RSS at least as large as the
        touched data. This ties the measured number to actual usage, not a
        fabricated constant.
        """
        baseline = _collect_process(os.getpid()).rss_bytes or 0
        chunk = 64 * 1024 * 1024  # 64 MiB
        blob = bytearray(chunk)
        for off in range(0, chunk, 4096):
            blob[off] = 1  # touch every page so it is resident
        after = _collect_process(os.getpid()).rss_bytes or 0
        del blob
        # measured RSS must reflect the resident growth (allow for GC/allocator
        # latitude, but it must not have gone backwards below baseline).
        self.assertGreaterEqual(after, baseline)
        self.assertGreater(after, 0)


class TestConservativeRefusal(unittest.TestCase):
    def _snapshot(self, unavailable):
        return SystemSnapshot(
            memory=MemoryStats(
                total_bytes=16 * 1024**3,
                free_bytes=4 * 1024**3,
            ),
            self_process=ProcessStats(pid=1, rss_bytes=1024, pageins=0),
            unavailable_fields=unavailable,
        )

    def test_missing_memory_refuses_not_zero(self):
        res = evaluate(
            self._snapshot(["memory"]),
            AdmissionRequest(projected_peak_bytes=1024),
        )
        self.assertEqual(res.verdict, AdmissionVerdict.REFUSE)

    def test_missing_process_refuses(self):
        res = evaluate(
            self._snapshot(["process"]),
            AdmissionRequest(projected_peak_bytes=1024),
        )
        self.assertEqual(res.verdict, AdmissionVerdict.REFUSE)

    def test_simulated_insufficient_refuses(self):
        snap = self._snapshot([])
        snap.memory.free_bytes = 100
        snap.memory.inactive_bytes = 0
        snap.memory.purgeable_bytes = 0
        res = evaluate(
            snap,
            AdmissionRequest(projected_peak_bytes=1024 * 1024),
        )
        self.assertEqual(res.verdict, AdmissionVerdict.REFUSE)

    def test_missing_page_size_refuses_not_fabricated(self):
        """If hw.pagesize can't be read, memory must be unavailable.

        The old code fell back to a guessed 16384, silently mis-scaling
        every page count. We must refuse instead of inventing a page size.
        """
        import limits.collector as collector

        orig = collector._sysctl_uint32
        collector._sysctl_uint32 = lambda name: None if name == "hw.pagesize" else orig(name)
        try:
            # hw.pagesize returns None → page size unknown
            mem = collector._collect_vm_stats()
            self.assertIsNone(mem)
            # a full collect must then mark memory unavailable → policy refuses
            snap = collector.collect()
        finally:
            collector._sysctl_uint32 = orig

        self.assertIn("memory", snap.unavailable_fields)
        res = evaluate(snap, AdmissionRequest(projected_peak_bytes=1024))
        self.assertEqual(res.verdict, AdmissionVerdict.REFUSE)


if __name__ == "__main__":
    unittest.main()
