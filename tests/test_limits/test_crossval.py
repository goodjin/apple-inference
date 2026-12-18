"""Independent cross-validation tests for the A06 limits collector (card A06).

Formalised from the uncommitted draft in the A06-test workspace
(tests/test_a06_limits/test_crossval.py, 14 cases). Triage result:

- kept: the collector cross-checks against independent macOS read-only
  sources (sysctl binary / vm_stat / df — different code paths from the
  collector's ctypes sysctlbyname and subprocess vm_stat parsing), plus the
  zero-swap no-false-pass guard;
- dropped: 6 policy scenarios duplicating tests/test_limits/test_policy.py,
  1 availability case duplicating
  tests/test_limits/test_collector_regression.py::test_memory_matches_vm_stat
  and contradicting the collector's documented free+inactive rule
  (MemoryStats.available_bytes excludes purgeable on purpose), and 1 case
  asserting the pre-A06-safe behaviour "RSS is None" that now contradicts
  tests/test_limits/test_cli.py::test_snapshot_shows_unavailable_fields.

No real stress test is run, no GPU, no model load, no process is stopped.
"""
import re
import subprocess
import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from limits.collector import (  # noqa: E402
    DiskStats,
    MemoryStats,
    ProcessStats,
    SwapStats,
    SystemSnapshot,
    collect,
)
from limits.policy import (  # noqa: E402
    AdmissionRequest,
    AdmissionVerdict,
    evaluate,
)

PS = 16384

# One display unit of `sysctl vm.swapusage`: it prints MiB with two
# decimals, so one displayed step is 0.01 MiB = 10485.76 bytes (kept as
# 10486 whole bytes).
_SWAP_DISPLAY_UNIT_BYTES = 10486


def _sysctl_uint64(name: str) -> int:
    return int(subprocess.check_output(["sysctl", "-n", name]))


def _vm_stat_pages() -> dict:
    raw = subprocess.check_output(["vm_stat"]).decode()

    def pv(label):
        m = re.search(rf"{re.escape(label)}:\s+(\d+)\.", raw)
        return int(m.group(1)) if m else 0

    return {
        "free": pv("Pages free"),
        "active": pv("Pages active"),
        "inactive": pv("Pages inactive"),
        "wired": pv("Pages wired down"),
        "purgeable": pv("Pages purgeable"),
        "speculative": pv("Pages speculative"),
        "compressor": pv("Pages occupied by compressor"),
    }


def _df_k(path="/") -> dict:
    line = subprocess.check_output(["df", "-k", path]).decode().splitlines()[1].split()
    return {"total": int(line[1]) * 1024, "used": int(line[2]) * 1024, "free": int(line[3]) * 1024}


def _swap_display_fields(raw: str) -> dict:
    """Parse `sysctl vm.swapusage` output into byte ints rebuilt from the display."""

    def mm(key):
        m = re.search(rf"{key}\s*=\s*([\d.]+)([MG])", raw)
        v = float(m.group(1))
        return int(v * 1024 * 1024) if m.group(2) == "M" else int(v * 1024**3)

    return {"total": mm("total"), "used": mm("used"), "free": mm("free")}


def _assert_bracketed_with_retry(case, ref_fn, value_fn, granularity, label, attempts=3):
    """Assert value lies between two independent reference samples, with retry.

    Two reads bracket whatever a moving quantity did in between; granularity
    covers the reference's own quantisation (df's 1K-block rounding, the
    two-decimal swap display). A write-then-delete round trip inside the
    reference window can push a single bracketing sample outside both
    references, so each attempt redoes the full ref_a -> value -> ref_b
    sequence with fresh reads; retrying handles sampling timing only and
    cannot mask a real disagreement — a fixed offset fails all attempts.
    """
    history = []
    for attempt in range(1, attempts + 1):
        ref_a = ref_fn()
        value = value_fn()
        ref_b = ref_fn()
        lo = min(ref_a, ref_b) - granularity
        hi = max(ref_a, ref_b) + granularity
        if lo <= value <= hi:
            return
        history.append(
            f"  attempt {attempt}: value={value} refs=({ref_a}, {ref_b}) bracket=[{lo}, {hi}]"
        )
    case.fail(f"{label}: not bracketed after {attempts} attempts:\n" + "\n".join(history))


class TestCollectorMatchesSystemSources(unittest.TestCase):
    """Cross-validate collector output against independent system tools."""

    def test_memory_total_and_pagesize_match_sysctl(self):
        snap = collect()
        self.assertEqual(snap.memory.total_bytes, _sysctl_uint64("hw.memsize"))
        self.assertEqual(snap.memory.page_size, int(subprocess.check_output(["sysctl", "-n", "hw.pagesize"])))

    def test_memory_fields_close_to_vm_stat(self):
        # The collector parses vm_stat with its own parser; this test parses
        # the same tool independently, so a field-label mix-up (the historic
        # bug class) shows up as a mismatch. Page counts are stable between
        # the two samples; free drifts because the raw kernel free count
        # folds in speculative pages on macOS, so it is bounded between the
        # vm_stat free and free+speculative instead of compared exactly.
        snap = collect()
        vs = _vm_stat_pages()
        for field, key in [
            ("active_bytes", "active"),
            ("inactive_bytes", "inactive"),
            ("wired_bytes", "wired"),
            ("speculative_bytes", "speculative"),
            ("purgeable_bytes", "purgeable"),
            ("compressor_bytes", "compressor"),
        ]:
            got = getattr(snap.memory, field)
            indep = vs[key] * PS
            rel = abs(got - indep) / max(indep, 1)
            self.assertLess(rel, 0.10, f"{field} collector={got} vm_stat={indep} reldiff={rel}")

        free = snap.memory.free_bytes
        self.assertGreaterEqual(free, vs["free"] * PS - PS * 4096)
        self.assertLessEqual(free, (vs["free"] + vs["speculative"]) * PS + PS * 4096)

    def test_swap_matches_sysctl(self):
        # sysctl(8) prints vm.swapusage as MiB with two decimals and it
        # ROUNDS: verified on this machine against the raw xsw_usage struct
        # (raw free 1394278400 B = 1329.6875 MiB prints as "1329.69M";
        # truncation would print "1329.68M"; the binary's format string is
        # "total = %.2fM used = %.2fM free = %.2fM"). The collector reads
        # the same struct via sysctlbyname in exact bytes. used/free move
        # between samples, so instead of a fixed tolerance (which only holds
        # while nothing swaps) we bracket against a reference read before and
        # after collect(), each side relaxed by one display unit (0.01 MiB,
        # the reference's own quantisation); the helper redoes the full
        # three-step sampling up to 3 times because a write-then-delete
        # round trip inside the reference window can defeat a single bracket.
        for field, attr in (
            ("total", "total_bytes"),
            ("used", "used_bytes"),
            ("free", "available_bytes"),
        ):
            _assert_bracketed_with_retry(
                self,
                lambda field=field: _swap_display_fields(
                    subprocess.check_output(["sysctl", "-n", "vm.swapusage"]).decode())[field],
                lambda attr=attr: getattr(collect().swap, attr),
                _SWAP_DISPLAY_UNIT_BYTES,
                f"swap {field}",
            )

    def test_disk_free_matches_df(self):
        # total is stable; free is not. A fixed tolerance only holds while
        # nothing writes to the volume, and even a single bracket can miss
        # when a write-then-delete round trip happens inside the reference
        # window, so the helper redoes ref_a -> collect() -> ref_b up to 3
        # times with fully fresh samples (retry handles sampling timing
        # only; see _assert_bracketed_with_retry).
        _assert_bracketed_with_retry(
            self,
            lambda: _df_k("/")["free"],
            lambda: collect().disk.free_bytes,
            4096,
            "disk free",
        )
        self.assertEqual(collect().disk.total_bytes, _df_k("/")["total"])

    def test_unavailable_fields_empty_when_all_present(self):
        # Independent sources (vm_stat, sysctl swap, df, proc_pid_rusage) all
        # succeed on a healthy system, so claiming anything unavailable would
        # be a false negative.
        snap = collect()
        self.assertEqual(snap.unavailable_fields, [])
        self.assertIn("memory", snap.available_fields)
        self.assertIn("swap", snap.available_fields)
        self.assertIn("disk", snap.available_fields)


class TestNoFalsePassOnInsufficient(unittest.TestCase):
    """Zero swap must not crash or mislead the policy: pressure 0.0, no
    division by zero, and the request is judged on memory alone."""

    def test_swap_total_zero_no_crash(self):
        snap = SystemSnapshot(
            memory=MemoryStats(total_bytes=16 * 1024**3, free_bytes=8 * 1024**3,
                               inactive_bytes=1 * 1024**3, page_size=PS),
            swap=SwapStats(total_bytes=0, used_bytes=0, available_bytes=0),
            disk=DiskStats(total_bytes=500 * 1024**3, used_bytes=100 * 1024**3,
                           free_bytes=400 * 1024**3),
            self_process=ProcessStats(pid=1),
            available_fields=["memory"], unavailable_fields=[])
        r = evaluate(snap, AdmissionRequest(projected_peak_bytes=1024, rollback_headroom_bytes=0))
        self.assertEqual(r.verdict, AdmissionVerdict.ADMIT)


if __name__ == "__main__":
    unittest.main()
