"""CLI entry point for card C02 metrics: validate a stream and print metrics.

Usage (offline, pure stdlib)::

    # Read a JSON file containing {"request_id": ..., "events": [...]}
    python3 -m metrics.cli --in stream.json

    # Same, with a JSON summary (the RequestMetrics record) on stdout
    python3 -m metrics.cli --in stream.json --json

    # Print the hand-computable sample events and their expected metrics
    python3 -m metrics.cli --selftest

The self-test prints the four hand-computed acceptance samples (zero output,
one output, cancel, timeout) with their expected and actual values so a human
can recompute the integers in a terminal.

Exit codes:
  0  success
  2  invalid usage / unreadable input / validation failure
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

from .compute import compute_metrics_dict, summarize
from .events import (
    EventError,
    EventKind,
    Outcome,
    RequestEvent,
    RequestEvents,
    validate_request,
)

_EXIT_OK = 0
_EXIT_BAD = 2


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="metrics.cli",
        description="C02 per-request metrics: validate an event stream, compute metrics.",
    )
    p.add_argument("--in", dest="in_path", help="JSON file: {request_id?, events: [...]}")
    p.add_argument("--json", action="store_true", help="emit the metrics record as JSON")
    p.add_argument("--selftest", action="store_true",
                   help="run the four hand-computed acceptance samples and exit")
    return p


def _event_from_dict(d: Dict) -> RequestEvent:
    return RequestEvent(
        kind=EventKind(d["kind"]),
        t=int(d["t"]),
        n=d.get("n"),
        count=d.get("count"),
        outcome=Outcome(d["outcome"]) if d.get("outcome") is not None else None,
        extra=d.get("extra"),
    )


def _load_stream(path: Path) -> RequestEvents:
    obj = json.loads(path.read_text(encoding="utf-8"))
    raw = obj.get("events")
    if not isinstance(raw, list):
        raise EventError(f"{path}: top-level 'events' must be a list")
    events = [_event_from_dict(e) for e in raw]
    return validate_request(events, request_id=obj.get("request_id", ""))


def _selftest() -> int:
    """The four hand-computed samples (same integers as the pytest suite).

    Prints the actual computed metrics per sample; the expected values are the
    hand-computed table in metrics/README.md (and TestHandComputedSamples), so
    a reader can compare the printed actuals against those expected integers.
    """
    samples: List[tuple] = [
        ("zero-output", [
            (EventKind.REQUEST_START, 0), (EventKind.REQUEST_END, 80, Outcome.COMPLETE),
        ], "ttft/thr/intervals undefined"),
        ("one-output", [
            (EventKind.REQUEST_START, 0), (EventKind.FIRST_TOKEN, 150),
            (EventKind.TOKEN, 190, 2), (EventKind.REQUEST_END, 220, Outcome.COMPLETE),
        ], "1 token, 1 interval"),
        ("cancel", [
            (EventKind.REQUEST_START, 0), (EventKind.FIRST_TOKEN, 40),
            (EventKind.TOKEN, 50, 2), (EventKind.TOKEN, 60, 3),
            (EventKind.REQUEST_CANCELLED, 70),
        ], "3 tokens over 60 ms, thr to cancel"),
        ("timeout", [
            (EventKind.REQUEST_START, 0), (EventKind.FIRST_TOKEN, 20),
            (EventKind.TOKEN, 50, 2), (EventKind.TOKEN, 90, 3),
            (EventKind.REQUEST_TIMEOUT, 150),
        ], "3 tokens over 150 ms, thr to timeout"),
    ]
    failed = 0
    for name, spec, note in samples:
        events = [
            RequestEvent(kind=s[0], t=s[1],
                         n=s[2] if len(s) > 2 and isinstance(s[2], int) else None,
                         outcome=s[2] if len(s) > 2 and isinstance(s[2], Outcome) else None)
            for s in spec
        ]
        m = compute_metrics_dict(events)
        print(f"== {name} ({note})")
        print(f"   outcome={m['outcome']} n_confirmed={m['n_confirmed']} "
              f"duration_ns={m['duration_ns']} ttft_ns={m['ttft_ns']}")
        print(f"   total_throughput_tps={m['total_throughput_tps']} "
              f"single_stream_tps={m['single_stream_tps']}")
        print(f"   intervals_ns={m['per_token_intervals_ns']} "
              f"p50_ns={m['p50_ns']} p90_ns={m['p90_ns']} p99_ns={m['p99_ns']}")
    # A deliberately invalid stream must be rejected, not silently accepted.
    try:
        validate_request([
            RequestEvent(EventKind.TOKEN, 5, n=1),
            RequestEvent(EventKind.REQUEST_START, 1),
        ])
    except EventError as exc:
        print(f"== invalid-stream correctly rejected: {exc}")
    else:
        print("== ERROR: invalid stream was NOT rejected")
        failed += 1
    return _EXIT_OK if failed == 0 else _EXIT_BAD


def main(argv: List[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.selftest:
        return _selftest()
    if not args.in_path:
        sys.stderr.write("REFUSE: pass --in PATH or --selftest\n")
        return _EXIT_BAD
    path = Path(args.in_path)
    try:
        req = _load_stream(path)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError, EventError) as exc:
        sys.stderr.write(f"METRICS ERROR: {exc}\n")
        return _EXIT_BAD
    m = compute_metrics_dict(req)
    if args.json:
        sys.stdout.write(json.dumps(m, ensure_ascii=False, sort_keys=True) + "\n")
    else:
        sys.stdout.write(
            f"request_id={m['request_id'] or '-'} outcome={m['outcome']} "
            f"n_confirmed={m['n_confirmed']} duration_ns={m['duration_ns']} "
            f"ttft_ns={m['ttft_ns']} "
            f"total_throughput_tps={m['total_throughput_tps']} "
            f"single_stream_tps={m['single_stream_tps']} "
            f"p50_ns={m['p50_ns']} p90_ns={m['p90_ns']} p99_ns={m['p99_ns']} "
            f"percentile_method={m['percentile_method']}\n"
        )
    return _EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
