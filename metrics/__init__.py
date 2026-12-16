"""Per-request serving metrics for the milestone engine (card C02).

This is the *definition and computation* layer only: it records the per-request
monotonic event vocabulary, validates streams, and computes first-token latency,
throughput and per-token-interval percentiles. It produces no data of its own --
downstream cards (C05 baseline, C06 audit) bring the events.

Public API
----------
- :class:`RequestEvent`, :class:`RequestEvents` -- event / stream data structures.
- :class:`EventKind`, :class:`Outcome`, :class:`EventError` -- vocabulary + error.
- :func:`validate_request` / :func:`make_request` -- stream validation.
- :func:`compute_metrics` -- all per-request metrics from one validated stream.
- :func:`percentile` -- nearest-rank percentile over sorted values.
- :class:`RequestMetrics` -- the computed-metric record.
- :func:`summarize` -- aggregate summary over many requests (C05/C06 convenience).

Hard rules honoured here: pure Python standard library only, no network, no
model inference, no clock access, no global RNG -- the module never fabricates
timing and never mutates its inputs.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

from .compute import (
    NS_PER_S,
    PERCENTILE_METHOD,
    RequestMetrics,
    compute_metrics,
    compute_metrics_dict,
    percentile,
    summarize,
    token_intervals_ns,
)
from .events import (
    TERMINAL_KINDS,
    TERMINAL_OUTCOME,
    EventError,
    EventKind,
    Outcome,
    RequestEvent,
    RequestEvents,
    make_request,
    validate_request,
)

__all__ = [
    "EventError",
    "EventKind",
    "NS_PER_S",
    "Outcome",
    "PERCENTILE_METHOD",
    "RequestEvent",
    "RequestEvents",
    "RequestMetrics",
    "TERMINAL_KINDS",
    "TERMINAL_OUTCOME",
    "compute_metrics",
    "compute_metrics_dict",
    "make_request",
    "percentile",
    "summarize",
    "token_intervals_ns",
    "validate_request",
]
