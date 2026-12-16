"""Tests for the admission policy (card A06).

Covers the full decision matrix: admit, refuse (memory, swap, disk, pressure,
unavailable data), reject (invalid input). Uses simulated inputs throughout —
no real stress test is started and no process is stopped.
"""
import unittest

from limits.collector import (
    DiskStats,
    MemoryStats,
    ProcessStats,
    SwapStats,
    SystemSnapshot,
)
from limits.policy import (
    AdmissionRequest,
    AdmissionVerdict,
    evaluate,
)


def _make_snapshot(
    total: int = 16 * 1024**3,  # 16 GB
    free: int = 4 * 1024**3,
    active: int = 6 * 1024**3,
    inactive: int = 3 * 1024**3,
    wired: int = 1 * 1024**3,
    speculative: int = 1 * 1024**3,
    purgeable: int = 512 * 1024**2,
    compressor: int = 512 * 1024**2,
    swap_total: int = 2 * 1024**3,
    swap_used: int = 512 * 1024**2,
    disk_total: int = 500 * 1024**3,
    disk_used: int = 400 * 1024**3,
    unavailable: list | None = None,
) -> SystemSnapshot:
    mem = MemoryStats(
        total_bytes=total,
        free_bytes=free,
        active_bytes=active,
        inactive_bytes=inactive,
        wired_bytes=wired,
        speculative_bytes=speculative,
        purgeable_bytes=purgeable,
        compressor_bytes=compressor,
        page_size=16384,
    )
    swap = SwapStats(
        total_bytes=swap_total,
        used_bytes=swap_used,
        available_bytes=swap_total - swap_used,
        encrypted=True,
    )
    disk = DiskStats(
        total_bytes=disk_total,
        used_bytes=disk_used,
        free_bytes=disk_total - disk_used,
        path="/",
    )
    return SystemSnapshot(
        memory=mem,
        swap=swap,
        disk=disk,
        self_process=ProcessStats(pid=1),
        available_fields=["memory", "swap", "disk", "process"],
        unavailable_fields=unavailable or [],
    )


class TestAdmissionRequest(unittest.TestCase):
    def test_valid_request(self):
        req = AdmissionRequest(projected_peak_bytes=1024, rollback_headroom_bytes=512)
        self.assertEqual(req.projected_peak_bytes, 1024)
        self.assertEqual(req.rollback_headroom_bytes, 512)

    def test_default_label(self):
        req = AdmissionRequest(projected_peak_bytes=1024, rollback_headroom_bytes=0)
        self.assertEqual(req.label, "")


class TestRejectOnInvalidInput(unittest.TestCase):
    def test_zero_peak_rejected(self):
        snap = _make_snapshot()
        req = AdmissionRequest(projected_peak_bytes=0, rollback_headroom_bytes=0)
        result = evaluate(snap, req)
        self.assertEqual(result.verdict, AdmissionVerdict.REJECT)

    def test_negative_peak_rejected(self):
        snap = _make_snapshot()
        req = AdmissionRequest(projected_peak_bytes=-100, rollback_headroom_bytes=0)
        result = evaluate(snap, req)
        self.assertEqual(result.verdict, AdmissionVerdict.REJECT)

    def test_negative_headroom_rejected(self):
        snap = _make_snapshot()
        req = AdmissionRequest(projected_peak_bytes=1024, rollback_headroom_bytes=-1)
        result = evaluate(snap, req)
        self.assertEqual(result.verdict, AdmissionVerdict.REJECT)


class TestRefuseOnUnavailableData(unittest.TestCase):
    def test_memory_unavailable_refused(self):
        snap = _make_snapshot(unavailable=["memory"])
        req = AdmissionRequest(projected_peak_bytes=1024, rollback_headroom_bytes=512)
        result = evaluate(snap, req)
        self.assertEqual(result.verdict, AdmissionVerdict.REFUSE)
        self.assertIn("unavailable", result.reason)


class TestRefuseOnPeakExceedsAvailable(unittest.TestCase):
    def test_peak_exceeds_available(self):
        snap = _make_snapshot(free=1024, inactive=0, purgeable=0)
        # available = 1024 + 0 + 0 = 1024
        req = AdmissionRequest(projected_peak_bytes=2048, rollback_headroom_bytes=0)
        result = evaluate(snap, req)
        self.assertEqual(result.verdict, AdmissionVerdict.REFUSE)
        self.assertIn("exceeds available", result.reason)

    def test_peak_equals_available_admitted(self):
        snap = _make_snapshot(free=1024, inactive=0, purgeable=0)
        req = AdmissionRequest(projected_peak_bytes=1024, rollback_headroom_bytes=0)
        result = evaluate(snap, req)
        self.assertEqual(result.verdict, AdmissionVerdict.ADMIT)


class TestRefuseOnPeakPlusHeadroomExceedsAvailable(unittest.TestCase):
    def test_peak_plus_headroom_exceeds_available(self):
        snap = _make_snapshot(free=4096, inactive=0, purgeable=0)
        # available = 4096
        req = AdmissionRequest(projected_peak_bytes=2048, rollback_headroom_bytes=2049)
        result = evaluate(snap, req)
        self.assertEqual(result.verdict, AdmissionVerdict.REFUSE)
        self.assertIn("exceeds available", result.reason)

    def test_peak_plus_headroom_equals_available_admitted(self):
        snap = _make_snapshot(free=4096, inactive=0, purgeable=0)
        req = AdmissionRequest(projected_peak_bytes=2048, rollback_headroom_bytes=2048)
        result = evaluate(snap, req)
        self.assertEqual(result.verdict, AdmissionVerdict.ADMIT)


class TestRefuseOnMemoryPressure(unittest.TestCase):
    def test_high_memory_pressure_refused(self):
        # active + wired + compressor > 0.85 * total
        snap = _make_snapshot(
            total=10 * 1024**3,
            free=1 * 1024**3,
            active=7 * 1024**3,
            inactive=0,
            wired=1 * 1024**3,
            purgeable=0,
            compressor=1 * 1024**3,
        )
        # non_reclaimable = 7 + 1 + 1 = 9 GB, total = 10 GB → 0.90 > 0.85
        req = AdmissionRequest(projected_peak_bytes=1024, rollback_headroom_bytes=0)
        result = evaluate(snap, req)
        self.assertEqual(result.verdict, AdmissionVerdict.REFUSE)
        self.assertIn("memory pressure", result.reason)

    def test_low_memory_pressure_admitted(self):
        snap = _make_snapshot(
            total=16 * 1024**3,
            free=8 * 1024**3,
            active=2 * 1024**3,
            inactive=3 * 1024**3,
            wired=1 * 1024**3,
            purgeable=1 * 1024**3,
            compressor=1 * 1024**3,
        )
        # non_reclaimable = 2 + 1 + 1 = 4 GB, total = 16 GB → 0.25 < 0.85
        req = AdmissionRequest(projected_peak_bytes=1024, rollback_headroom_bytes=0)
        result = evaluate(snap, req)
        self.assertEqual(result.verdict, AdmissionVerdict.ADMIT)


class TestRefuseOnSwapPressure(unittest.TestCase):
    def test_high_swap_pressure_refused(self):
        snap = _make_snapshot(
            swap_total=2 * 1024**3,
            swap_used=1900 * 1024**2,  # > 0.90 * 2 GB
        )
        req = AdmissionRequest(projected_peak_bytes=1024, rollback_headroom_bytes=0)
        result = evaluate(snap, req)
        self.assertEqual(result.verdict, AdmissionVerdict.REFUSE)
        self.assertIn("swap pressure", result.reason)

    def test_low_swap_pressure_admitted(self):
        snap = _make_snapshot(
            swap_total=2 * 1024**3,
            swap_used=512 * 1024**2,  # 0.25 < 0.90
        )
        req = AdmissionRequest(projected_peak_bytes=1024, rollback_headroom_bytes=0)
        result = evaluate(snap, req)
        self.assertEqual(result.verdict, AdmissionVerdict.ADMIT)


class TestRefuseOnDiskPressure(unittest.TestCase):
    def test_high_disk_pressure_refused(self):
        snap = _make_snapshot(
            disk_total=500 * 1024**3,
            disk_used=490 * 1024**3,  # 0.98 > 0.95
        )
        req = AdmissionRequest(projected_peak_bytes=1024, rollback_headroom_bytes=0)
        result = evaluate(snap, req)
        self.assertEqual(result.verdict, AdmissionVerdict.REFUSE)
        self.assertIn("disk pressure", result.reason)

    def test_low_disk_pressure_admitted(self):
        snap = _make_snapshot(
            disk_total=500 * 1024**3,
            disk_used=400 * 1024**3,  # 0.80 < 0.95
        )
        req = AdmissionRequest(projected_peak_bytes=1024, rollback_headroom_bytes=0)
        result = evaluate(snap, req)
        self.assertEqual(result.verdict, AdmissionVerdict.ADMIT)


class TestAdmit(unittest.TestCase):
    def test_normal_admit(self):
        snap = _make_snapshot()
        req = AdmissionRequest(projected_peak_bytes=1024 * 1024**2, rollback_headroom_bytes=512 * 1024**2)
        result = evaluate(snap, req)
        self.assertEqual(result.verdict, AdmissionVerdict.ADMIT)
        self.assertGreater(result.measured_available_bytes, 0)

    def test_very_small_request_admitted(self):
        snap = _make_snapshot()
        req = AdmissionRequest(projected_peak_bytes=1, rollback_headroom_bytes=0)
        result = evaluate(snap, req)
        self.assertEqual(result.verdict, AdmissionVerdict.ADMIT)

    def test_zero_headroom_admitted(self):
        snap = _make_snapshot(free=4096, inactive=0, purgeable=0)
        req = AdmissionRequest(projected_peak_bytes=1024, rollback_headroom_bytes=0)
        result = evaluate(snap, req)
        self.assertEqual(result.verdict, AdmissionVerdict.ADMIT)


class TestMeasuredVsSimulated(unittest.TestCase):
    """Ensure measured data and simulated inputs are kept separate."""

    def test_result_contains_both_sources(self):
        snap = _make_snapshot(free=8192, inactive=0, purgeable=0)
        req = AdmissionRequest(projected_peak_bytes=1024, rollback_headroom_bytes=512)
        result = evaluate(snap, req)
        self.assertEqual(result.verdict, AdmissionVerdict.ADMIT)
        self.assertEqual(result.measured_available_bytes, 8192)
        self.assertEqual(result.projected_peak_bytes, 1024)
        self.assertEqual(result.rollback_headroom_bytes, 512)


if __name__ == "__main__":
    unittest.main()
