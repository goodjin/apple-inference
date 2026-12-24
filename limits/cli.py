"""Command-line interface for the resource admission tool.

Usage::

    python -m limits snapshot           # print measured system state
    python -m limits check --peak BYTES --headroom BYTES   # evaluate a request

All values are in bytes. The ``check`` subcommand takes simulated inputs
(projected peak and rollback headroom) and evaluates them against the
measured system state. It never starts a stress test, kills a process, or
changes service configuration.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

from .collector import SystemSnapshot, collect
from .policy import AdmissionRequest, AdmissionVerdict, evaluate


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="limits",
        description="Resource admission control for the inference engine (card A06).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    snap = sub.add_parser("snapshot", help="print measured system state as JSON")
    snap.add_argument("--indent", type=int, default=2, help="JSON indent (default 2)")

    check = sub.add_parser("check", help="evaluate an admission request")
    check.add_argument(
        "--peak",
        type=int,
        required=True,
        help="projected peak memory for the new load, in bytes (simulated)",
    )
    check.add_argument(
        "--headroom",
        type=int,
        required=True,
        help="rollback headroom to reserve, in bytes (simulated)",
    )
    check.add_argument(
        "--label",
        type=str,
        default="",
        help="optional label for the request",
    )
    check.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indent (default 2)",
    )
    return parser


def _snapshot_to_dict(snap: SystemSnapshot) -> dict:
    return {
        "memory": {
            "total_bytes": snap.memory.total_bytes,
            "free_bytes": snap.memory.free_bytes,
            "active_bytes": snap.memory.active_bytes,
            "inactive_bytes": snap.memory.inactive_bytes,
            "wired_bytes": snap.memory.wired_bytes,
            "speculative_bytes": snap.memory.speculative_bytes,
            "purgeable_bytes": snap.memory.purgeable_bytes,
            "compressor_bytes": snap.memory.compressor_bytes,
            "page_size": snap.memory.page_size,
            "available_bytes": snap.memory.available_bytes,
        },
        "swap": {
            "total_bytes": snap.swap.total_bytes,
            "used_bytes": snap.swap.used_bytes,
            "available_bytes": snap.swap.available_bytes,
            "encrypted": snap.swap.encrypted,
        },
        "disk": {
            "total_bytes": snap.disk.total_bytes,
            "used_bytes": snap.disk.used_bytes,
            "free_bytes": snap.disk.free_bytes,
            "path": snap.disk.path,
        },
        "self_process": {
            "pid": snap.self_process.pid,
            "rss_bytes": snap.self_process.rss_bytes,
            "pageins": snap.self_process.pageins,
            "bytes_read": snap.self_process.bytes_read,
            "bytes_written": snap.self_process.bytes_written,
        },
        "available_fields": snap.available_fields,
        "unavailable_fields": snap.unavailable_fields,
    }


def _exit_code_for(verdict: AdmissionVerdict) -> int:
    if verdict == AdmissionVerdict.ADMIT:
        return 0
    if verdict == AdmissionVerdict.REFUSE:
        return 1
    return 2  # REJECT


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "snapshot":
        snap = collect()
        json.dump(_snapshot_to_dict(snap), sys.stdout, indent=args.indent)
        sys.stdout.write("\n")
        return 0

    if args.command == "check":
        snap = collect()
        request = AdmissionRequest(
            projected_peak_bytes=args.peak,
            rollback_headroom_bytes=args.headroom,
            label=args.label,
        )
        result = evaluate(snap, request)
        output = {
            "verdict": result.verdict.value,
            "reason": result.reason,
            "measured_available_bytes": result.measured_available_bytes,
            "projected_peak_bytes": result.projected_peak_bytes,
            "rollback_headroom_bytes": result.rollback_headroom_bytes,
        }
        json.dump(output, sys.stdout, indent=args.indent)
        sys.stdout.write("\n")
        return _exit_code_for(result.verdict)

    parser.error(f"unknown command {args.command!r}")
    return 2  # unreachable
