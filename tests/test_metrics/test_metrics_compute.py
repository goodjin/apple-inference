"""C02 acceptance tests: per-request monotonic event stream + metric computation.

Card C02 (docs/engine/tasks/C.md) requires a new ``metrics/`` module that:
  - defines a per-request monotonic-time event stream (request_start,
    first_token, token_i, request_end/cancel/timeout) serializable to JSON;
  - computes first-token latency, total throughput (tokens/s) and per-token
    interval percentiles (P50/P90/P99, with the interpolation method stated);
  - validates event streams and refuses illegal input instead of failing
    silently;
  - ships a dedicated acceptance sample per situation -- zero output, one
    output, cancel, timeout -- whose expected values are hand-computed with
    integer-millisecond events and asserted exactly.

These tests read no external data: every expected number is a hand-computed
integer (or a rational derived from integers) written directly in this file,
independent of the code under test. The suite is registered with ctest in
CMakeLists.txt as the ``c02_metrics_pytest`` test (located via find_program for
Python and pytest; if either is missing that ctest entry is marked skipped
rather than failing configuration). It can be run directly:
    python -m pytest tests/test_metrics/test_metrics_compute.py -q
or through ctest alongside the C++ suites:
    ctest --test-dir <build> -R c02_metrics_pytest --output-on-failure
"""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

# Make the repo root importable so ``import metrics`` resolves to the top-level
# package (same trick the C01 suite / tests conftest.py apply).
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from metrics import (  # noqa: E402
    EventError,
    EventKind,
    NS_PER_S,
    Outcome,
    RequestEvent,
    compute_metrics,
    compute_metrics_dict,
    make_request,
    percentile,
    summarize,
    validate_request,
)

_METRICS_DIR = _REPO_ROOT / "metrics"


# ---------------------------------------------------------------------------
# 1. The four hand-computed acceptance samples (the card's dedicated tests).
#    Every expected value is derived by hand from integer-millisecond events,
#    independent of the implementation. All timestamps are ms since request
#    arrival (monotonic ns in the real module; we pass ns via * 1_000_000).
# ---------------------------------------------------------------------------
MS = 1_000_000  # 1 ms in ns


def _tok(kind_t, t_ms, n=None, outcome=None):
    return RequestEvent(kind=kind_t, t=t_ms * MS, n=n, outcome=outcome)


class TestHandComputedSamples:
    """C02 dedicated acceptance: zero output / one output / cancel / timeout."""

    def test_zero_output_no_tokens(self):
        """Zero output: start + clean end. TTFT, throughput, intervals all
        undefined -- reported as None, never as a fake 0."""
        events = [
            _tok(EventKind.REQUEST_START, 0),
            _tok(EventKind.REQUEST_END, 80, outcome=Outcome.COMPLETE),
        ]
        m = compute_metrics(events)
        assert m.outcome is Outcome.COMPLETE
        assert m.n_confirmed == 0
        assert m.duration_ns == 80 * MS
        assert m.ttf_ns is None and m.ttft_s is None
        assert m.total_throughput_tps is None
        assert m.single_stream_tps is None
        assert m.per_token_intervals_ns == []
        assert m.p50_ns is None and m.p90_ns is None and m.p99_ns is None

    def test_one_output_single_token(self):
        """One output: start, first token @150ms, token @190ms (2 confirmed),
        end @220ms. 1 interval = 40ms. Total thr = 2/0.220. Single-stream thr
        = (2-1)/(0.220-0.150) = 1/0.070. Percentiles over one value = 40ms."""
        events = [
            _tok(EventKind.REQUEST_START, 0),
            _tok(EventKind.FIRST_TOKEN, 150),
            _tok(EventKind.TOKEN, 190, n=2),
            _tok(EventKind.REQUEST_END, 220, outcome=Outcome.COMPLETE),
        ]
        m = compute_metrics(events)
        assert m.n_confirmed == 2
        assert m.duration_ns == 220 * MS
        assert m.ttf_ns == 150 * MS and m.ttft_s == pytest.approx(150 / 1000)
        assert m.total_throughput_tps == pytest.approx(2 / 0.220)
        assert m.single_stream_tps == pytest.approx(1 / 0.040)
        assert m.per_token_intervals_ns == [40 * MS]
        assert m.p50_ns == m.p90_ns == m.p99_ns == 40 * MS

    def test_cancel_counts_to_cancel_instant(self):
        """Cancel: 3 tokens confirmed, cancel arrives @70ms. Throughput is
        measured to the cancel instant (70ms), not to any later end. Intervals
        come from the 3 token timestamps."""
        events = [
            _tok(EventKind.REQUEST_START, 0),
            _tok(EventKind.FIRST_TOKEN, 40),
            _tok(EventKind.TOKEN, 50, n=2),
            _tok(EventKind.TOKEN, 60, n=3),
            _tok(EventKind.REQUEST_CANCELLED, 70),
        ]
        m = compute_metrics(events)
        assert m.outcome is Outcome.CANCELLED
        assert m.n_confirmed == 3
        assert m.duration_ns == 70 * MS
        assert m.total_throughput_tps == pytest.approx(3 / 0.070)
        # single-stream: (3-1) / (last 60ms - first 40ms) = 2/0.020
        assert m.single_stream_tps == pytest.approx(2 / 0.020)
        assert m.per_token_intervals_ns == [10 * MS, 10 * MS]
        assert m.p50_ns == 10 * MS and m.p90_ns == 10 * MS and m.p99_ns == 10 * MS

    def test_timeout_counts_to_timeout_instant(self):
        """Timeout: 3 tokens confirmed, timeout @150ms. Throughput measured to
        the timeout instant (150ms)."""
        events = [
            _tok(EventKind.REQUEST_START, 0),
            _tok(EventKind.FIRST_TOKEN, 20),
            _tok(EventKind.TOKEN, 50, n=2),
            _tok(EventKind.TOKEN, 90, n=3),
            _tok(EventKind.REQUEST_TIMEOUT, 150),
        ]
        m = compute_metrics(events)
        assert m.outcome is Outcome.TIMEOUT
        assert m.n_confirmed == 3
        assert m.duration_ns == 150 * MS
        assert m.total_throughput_tps == pytest.approx(3 / 0.150)
        # single-stream: (3-1) / (last 90ms - first 20ms) = 2/0.070
        assert m.single_stream_tps == pytest.approx(2 / 0.070)
        assert m.per_token_intervals_ns == [30 * MS, 40 * MS]
        # nearest-rank over [30,40]: P50 rank=ceil(50*2/100)=1 -> 30; P90/P99 -> 40
        assert m.p50_ns == 30 * MS
        assert m.p90_ns == 40 * MS
        assert m.p99_ns == 40 * MS

    def test_four_samples_all_agree_with_hand_table(self):
        """One combined assertion of the hand-computed table (the report's
        sample table), so a regression is caught even if individual asserts
        above are relaxed."""
        samples = {
            "zero": {
                "n": 0, "dur": 80, "ttft": None,
                "total": None, "ss": None, "iv": [],
                "p50": None, "p90": None, "p99": None,
            },
            "one": {
                "n": 2, "dur": 220, "ttft": 150,
                "total": 2 / 0.220, "ss": 1 / 0.040, "iv": [40],
                "p50": 40, "p90": 40, "p99": 40,
            },
            "cancel": {
                "n": 3, "dur": 70, "ttft": 40,
                "total": 3 / 0.070, "ss": 2 / 0.020, "iv": [10, 10],
                "p50": 10, "p90": 10, "p99": 10,
            },
            "timeout": {
                "n": 3, "dur": 150, "ttft": 20,
                "total": 3 / 0.150, "ss": 2 / 0.070, "iv": [30, 40],
                "p50": 30, "p90": 40, "p99": 40,
            },
        }
        streams = {
            "zero": [
                _tok(EventKind.REQUEST_START, 0),
                _tok(EventKind.REQUEST_END, 80, outcome=Outcome.COMPLETE),
            ],
            "one": [
                _tok(EventKind.REQUEST_START, 0), _tok(EventKind.FIRST_TOKEN, 150),
                _tok(EventKind.TOKEN, 190, n=2),
                _tok(EventKind.REQUEST_END, 220, outcome=Outcome.COMPLETE),
            ],
            "cancel": [
                _tok(EventKind.REQUEST_START, 0), _tok(EventKind.FIRST_TOKEN, 40),
                _tok(EventKind.TOKEN, 50, n=2), _tok(EventKind.TOKEN, 60, n=3),
                _tok(EventKind.REQUEST_CANCELLED, 70),
            ],
            "timeout": [
                _tok(EventKind.REQUEST_START, 0), _tok(EventKind.FIRST_TOKEN, 20),
                _tok(EventKind.TOKEN, 50, n=2), _tok(EventKind.TOKEN, 90, n=3),
                _tok(EventKind.REQUEST_TIMEOUT, 150),
            ],
        }
        for name, ev in samples.items():
            m = compute_metrics(streams[name])
            assert m.n_confirmed == ev["n"], name
            assert m.duration_ns == ev["dur"] * MS, name
            assert m.ttf_ns == (ev["ttft"] * MS if ev["ttft"] is not None else None), name
            if ev["total"] is None:
                assert m.total_throughput_tps is None, name
            else:
                assert m.total_throughput_tps == pytest.approx(ev["total"]), name
            if ev["ss"] is None:
                assert m.single_stream_tps is None, name
            else:
                assert m.single_stream_tps == pytest.approx(ev["ss"]), name
            assert m.per_token_intervals_ns == [i * MS for i in ev["iv"]], name
            assert m.p50_ns == (ev["p50"] * MS if ev["p50"] is not None else None), name
            assert m.p90_ns == (ev["p90"] * MS if ev["p90"] is not None else None), name
            assert m.p99_ns == (ev["p99"] * MS if ev["p99"] is not None else None), name


# ---------------------------------------------------------------------------
# 2. Event-stream validation: illegal input must raise, never pass silently.
# ---------------------------------------------------------------------------
class TestValidation:
    def test_empty_stream_rejected(self):
        with pytest.raises(EventError):
            validate_request([])

    def test_missing_request_start_rejected(self):
        with pytest.raises(EventError):
            validate_request([_tok(EventKind.REQUEST_END, 5, outcome=Outcome.COMPLETE)])

    def test_duplicate_request_start_rejected(self):
        with pytest.raises(EventError):
            validate_request([_tok(EventKind.REQUEST_START, 0),
                              _tok(EventKind.REQUEST_START, 1)])

    def test_non_monotonic_timestamp_rejected(self):
        with pytest.raises(EventError):
            validate_request([_tok(EventKind.REQUEST_START, 10),
                              _tok(EventKind.FIRST_TOKEN, 5)])

    def test_equal_timestamps_rejected(self):
        with pytest.raises(EventError):
            validate_request([_tok(EventKind.REQUEST_START, 5),
                              _tok(EventKind.FIRST_TOKEN, 5)])

    def test_token_before_start_rejected(self):
        with pytest.raises(EventError):
            validate_request([_tok(EventKind.TOKEN, 5, n=1)])

    def test_token_out_of_order_rejected(self):
        with pytest.raises(EventError):
            validate_request([_tok(EventKind.REQUEST_START, 0),
                              _tok(EventKind.TOKEN, 50, n=2),
                              _tok(EventKind.TOKEN, 40, n=1)])

    def test_first_token_n_must_be_one(self):
        # first_token confirms token #1; n=2 is illegal.
        with pytest.raises(EventError):
            validate_request([_tok(EventKind.REQUEST_START, 0),
                              _tok(EventKind.FIRST_TOKEN, 50, n=2)])

    def test_first_token_n_one_ok(self):
        req = validate_request([_tok(EventKind.REQUEST_START, 0),
                                _tok(EventKind.FIRST_TOKEN, 50, n=1),
                                _tok(EventKind.TOKEN, 60, n=2),
                                _tok(EventKind.REQUEST_END, 70, outcome=Outcome.COMPLETE)])
        assert req.n_confirmed == 2

    def test_token_n_not_increasing_rejected(self):
        with pytest.raises(EventError):
            validate_request([_tok(EventKind.REQUEST_START, 0),
                              _tok(EventKind.TOKEN, 50, n=1),
                              _tok(EventKind.TOKEN, 60, n=1)])

    def test_event_after_terminal_rejected(self):
        with pytest.raises(EventError):
            validate_request([_tok(EventKind.REQUEST_START, 0),
                              _tok(EventKind.REQUEST_END, 10, outcome=Outcome.COMPLETE),
                              _tok(EventKind.TOKEN, 20, n=1)])

    def test_duplicate_terminal_rejected(self):
        with pytest.raises(EventError):
            validate_request([_tok(EventKind.REQUEST_START, 0),
                              _tok(EventKind.REQUEST_END, 10, outcome=Outcome.COMPLETE),
                              _tok(EventKind.REQUEST_END, 20, outcome=Outcome.COMPLETE)])

    def test_terminal_before_start_rejected(self):
        with pytest.raises(EventError):
            validate_request([_tok(EventKind.REQUEST_END, 10, outcome=Outcome.COMPLETE)])

    def test_request_end_without_outcome_rejected(self):
        ev = RequestEvent(kind=EventKind.REQUEST_END, t=10)
        with pytest.raises(EventError):
            validate_request([_tok(EventKind.REQUEST_START, 0), ev])

    def test_unknown_kind_rejected(self):
        with pytest.raises(ValueError):
            RequestEvent(kind="not_a_kind", t=1)

    def test_valid_stream_returns_request_events(self):
        req = validate_request([_tok(EventKind.REQUEST_START, 0),
                                _tok(EventKind.REQUEST_END, 5, outcome=Outcome.COMPLETE)],
                               request_id="r1")
        assert req.request_id == "r1"
        assert req.outcome is Outcome.COMPLETE


# ---------------------------------------------------------------------------
# 3. Percentile method: nearest-rank, stated and reproducible.
# ---------------------------------------------------------------------------
class TestPercentile:
    def test_empty_returns_none(self):
        assert percentile([], 50) is None

    def test_single_value(self):
        assert percentile([42], 99) == 42

    def test_nearest_rank_over_two(self):
        # [30, 40] ms; P50 rank 1 -> 30; P90/P99 rank 2 -> 40
        assert percentile([30, 40], 50) == 30
        assert percentile([30, 40], 90) == 40
        assert percentile([30, 40], 99) == 40

    def test_p_out_of_range_rejected(self):
        with pytest.raises(ValueError):
            percentile([1, 2], 0)
        with pytest.raises(ValueError):
            percentile([1, 2], 101)

    def test_method_is_stated(self):
        m = compute_metrics([_tok(EventKind.REQUEST_START, 0),
                             _tok(EventKind.REQUEST_END, 5, outcome=Outcome.COMPLETE)])
        assert m.percentile_method
        assert "nearest-rank" in m.percentile_method


# ---------------------------------------------------------------------------
# 4. JSON serialization round-trip.
# ---------------------------------------------------------------------------
class TestSerialization:
    def test_stream_serializes_to_json_and_back(self):
        events = [
            _tok(EventKind.REQUEST_START, 0),
            _tok(EventKind.FIRST_TOKEN, 10),
            _tok(EventKind.TOKEN, 20, n=2),
            _tok(EventKind.REQUEST_END, 30, outcome=Outcome.COMPLETE),
        ]
        req = make_request(events, request_id="r-1")
        blob = req.to_json()
        obj = json.loads(blob)
        assert obj["request_id"] == "r-1"
        kinds = [e["kind"] for e in obj["events"]]
        assert kinds == ["request_start", "first_token", "token", "request_end"]
        # terminal carries its outcome as a string
        assert obj["events"][-1]["outcome"] == "complete"

    def test_metrics_record_json_ready(self):
        m = compute_metrics([_tok(EventKind.REQUEST_START, 0),
                             _tok(EventKind.REQUEST_END, 5, outcome=Outcome.COMPLETE)])
        d = m.to_dict()
        # every value must be JSON-serializable
        json.dumps(d)


# ---------------------------------------------------------------------------
# 5. summarize() aggregates over many requests.
# ---------------------------------------------------------------------------
class TestSummarize:
    def test_summary_counts_and_throughput(self):
        reqs = [
            [_tok(EventKind.REQUEST_START, 0), _tok(EventKind.FIRST_TOKEN, 10),
             _tok(EventKind.TOKEN, 20, n=2),
             _tok(EventKind.REQUEST_END, 40, outcome=Outcome.COMPLETE)],
            [_tok(EventKind.REQUEST_START, 0), _tok(EventKind.REQUEST_END, 60, outcome=Outcome.CANCELLED)],
        ]
        s = summarize(reqs)
        assert s["all"]["n_requests"] == 2
        assert s["all"]["n_tokens"] == 2          # 2 + 0
        assert s["complete"]["n_requests"] == 1
        assert s["cancelled"]["n_requests"] == 1
        # total throughput over all: 2 tokens / (40+60)ms = 2/0.100
        assert s["all"]["total_throughput_tps"] == pytest.approx(2 / 0.100)


# ---------------------------------------------------------------------------
# 6. CLI self-test + ctest discoverability + failure propagation.
# ---------------------------------------------------------------------------
class TestCliAndCtest:
    def test_cli_selftest_exits_zero(self):
        proc = subprocess.run(
            [sys.executable, "-m", "metrics.cli", "--selftest"],
            capture_output=True, text=True, cwd=str(_REPO_ROOT),
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "invalid-stream correctly rejected" in proc.stdout

    def test_cli_rejects_null_timestamp_nonzero(self, tmp_path):
        """A JSON stream with t:null must be treated as invalid input (exit 2),
        not crash with a TypeError traceback."""
        bad = tmp_path / "stream.json"
        bad.write_text(json.dumps({
            "request_id": "x",
            "events": [
                {"kind": "request_start", "t": None},
                {"kind": "request_end", "t": 5, "outcome": "complete"},
            ],
        }), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "metrics.cli", "--in", str(bad)],
            capture_output=True, text=True, cwd=str(_REPO_ROOT),
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        assert proc.returncode != 0
        assert "METRICS ERROR" in proc.stderr

    def test_cli_rejects_invalid_stream_nonzero(self, tmp_path):
        bad = tmp_path / "stream.json"
        bad.write_text(json.dumps({
            "request_id": "x",
            "events": [
                {"kind": "token", "t": 5, "n": 1},
                {"kind": "request_start", "t": 1},
            ],
        }), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "metrics.cli", "--in", str(bad)],
            capture_output=True, text=True, cwd=str(_REPO_ROOT),
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        assert proc.returncode != 0
        assert "METRICS ERROR" in proc.stderr

    def test_metrics_test_runs_via_pytest_and_passes(self):
        this_file = Path(__file__).resolve()
        target = f"{this_file}::TestHandComputedSamples::test_zero_output_no_tokens"
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", target, "-q", "--no-header",
             "-p", "no:cacheprovider"],
            capture_output=True, text=True, cwd=str(_REPO_ROOT),
        )
        assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-1000:]
        assert "passed" in proc.stdout.lower()

    def test_failure_propagates_nonzero_exit(self, tmp_path):
        """A tampered stream (out-of-order token) must make the CLI fail with a
        non-zero exit, proving a bad stream is caught loudly."""
        bad = tmp_path / "stream.json"
        bad.write_text(json.dumps({
            "request_id": "x",
            "events": [
                {"kind": "request_start", "t": 0},
                {"kind": "token", "t": 50, "n": 2},
                {"kind": "token", "t": 40, "n": 1},
            ],
        }), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "metrics.cli", "--in", str(bad)],
            capture_output=True, text=True, cwd=str(_REPO_ROOT),
        )
        assert proc.returncode != 0, proc.stdout

    def test_module_is_pure_stdlib(self):
        """No third-party / networking / inference imports in the metrics module."""
        for name in ("events.py", "compute.py", "cli.py", "__init__.py"):
            src = (_METRICS_DIR / name).read_text(encoding="utf-8")
            for forbidden in ("import requests", "import urllib", "import http",
                              "import socket", "import torch", "import numpy",
                              "import transformers"):
                assert forbidden not in src, f"{name} imports forbidden: {forbidden}"

    def test_no_clock_or_network_calls(self):
        """The module must never read the clock or open a socket."""
        for name in ("events.py", "compute.py", "cli.py"):
            src = (_METRICS_DIR / name).read_text(encoding="utf-8")
            for forbidden in ("time.time", "time.monotonic", "time.perf_counter",
                              "socket.socket", "urllib.request", "requests.get"):
                assert forbidden not in src, f"{name} references forbidden: {forbidden}"
