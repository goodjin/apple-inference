"""Per-request metric computation from a monotonic event stream (card C02).

Everything here is computed from a validated :class:`metrics.events.RequestEvents`
so no metric can be produced from a malformed stream. The module is pure
standard-library, never reads a clock, the network, or any global state, and is
safe to run in-process or as a separate checker (C06 recomputes from these same
inputs).

Definitions (V2: ``TTFT = first visible output - request arrival, including
queueing``; single-stream generation rate = ``(confirmed - 1) /
(last confirmation - first confirmation)``)

* **ttft_s** -- first token latency: ``first_token.t - request_start.t``. If the
  request never produced a token, TTFT is *undefined* and reported as ``None``
  (an integer would falsely look like a measured zero).
* **total_throughput_tps** -- whole-request throughput: ``n_confirmed /
  duration_ns(start -> terminal)``. For a cancelled request this is deliberately
  measured to the cancel instant, so it counts only what was actually produced.
* **single_stream_tps** -- generation-window throughput: ``(n_confirmed - 1) /
  duration_ns(first token -> last token)``, per V2; ``None`` when fewer than two
  tokens were confirmed or the window has zero length (never a divide-by-zero
  crash).
* **per_token_intervals_ns / _s** -- consecutive gaps between token
  confirmations (first token, then each ``token`` event) in arrival order.
* **p50 / p90 / p99** -- percentiles of those gaps. We use the *nearest-rank*
  method (1-based rank ``ceil(p * N / 100)``, i.e. the smallest value whose rank
  fraction is >= p), which is the standard "at least p% of values <= x"
  definition, is exactly reproducible, and does not invent values between
  samples. With ``N = 1`` every percentile is that value; with ``N = 0``
  percentiles are ``None``. The interpolated ("linear between closest ranks")
  method would give the same answers for N <= 2 but differs for N >= 3; the
  choice is documented in :data:`PERCENTILE_METHOD` and in ``metrics/README.md``.

All seconds values are floats (ns / 1e9) so sub-millisecond gaps survive;
timestamps themselves stay integer nanoseconds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .events import (
    EventKind,
    EventError,
    Outcome,
    RequestEvents,
    RequestEvent,
    validate_request,
)

NS_PER_S = 1_000_000_000.0
#: The percentile method used by :func:`percentile`; see module docstring.
PERCENTILE_METHOD = "nearest-rank (ceil(p*N/100), 1-based rank)"


@dataclass
class RequestMetrics:
    """Computed metrics for one request. ``None`` means "undefined"."""

    request_id: str
    outcome: Optional[Outcome]
    n_confirmed: int
    duration_ns: Optional[int]
    ttf_ns: Optional[int]
    ttft_s: Optional[float]
    total_throughput_tps: Optional[float]
    single_stream_tps: Optional[float]
    per_token_intervals_ns: List[int]
    per_token_intervals_s: List[float]
    p50_ns: Optional[int]
    p90_ns: Optional[int]
    p99_ns: Optional[int]
    percentile_method: str

    def to_dict(self) -> Dict:
        return {
            "request_id": self.request_id,
            "outcome": self.outcome.value if self.outcome else None,
            "n_confirmed": self.n_confirmed,
            "duration_ns": self.duration_ns,
            "ttft_ns": self.ttf_ns,
            "ttft_s": self.ttft_s,
            "total_throughput_tps": self.total_throughput_tps,
            "single_stream_tps": self.single_stream_tps,
            "per_token_intervals_ns": list(self.per_token_intervals_ns),
            "per_token_intervals_s": list(self.per_token_intervals_s),
            "p50_ns": self.p50_ns,
            "p90_ns": self.p90_ns,
            "p99_ns": self.p99_ns,
            "percentile_method": self.percentile_method,
        }


# ---------------------------------------------------------------------------
# Small pure helpers (also exported for the tests)
# ---------------------------------------------------------------------------

def _token_timeline(events: Sequence[RequestEvent]) -> List[RequestEvent]:
    """Token confirmation points in order: ``first_token`` then ``token`` events.

    If a stream has ``token`` events but no ``first_token`` (an adapter that
    forgets to emit it), we still build the timeline from the ``token`` events
    -- TTFT is reported as undefined, but intervals and throughput stay
    computable. If both are missing the timeline is empty.
    """
    timeline: List[RequestEvent] = []
    saw_first = False
    for e in events:
        if e.kind is EventKind.FIRST_TOKEN and not saw_first:
            timeline.append(e)
            saw_first = True
        elif e.kind is EventKind.TOKEN:
            timeline.append(e)
    return timeline


def token_intervals_ns(events: Sequence[RequestEvent]) -> List[int]:
    """Consecutive token-confirmation gaps in ns (empty with < 2 tokens)."""
    tl = _token_timeline(events)
    return [tl[i].t - tl[i - 1].t for i in range(1, len(tl))]


def percentile(sorted_values: Sequence[int], p: float) -> Optional[int]:
    """Nearest-rank percentile of an already-sorted sequence (see module doc).

    ``None`` for an empty sequence; ``p`` in (0, 100]. For N = 1 the answer is
    that value for every p.
    """
    n = len(sorted_values)
    if n == 0:
        return None
    if not 0 < p <= 100:
        raise ValueError(f"percentile p must be in (0, 100], got {p}")
    rank = max(1, math.ceil(p * n / 100))
    return int(sorted_values[rank - 1])


# ---------------------------------------------------------------------------
# The main entry point
# ---------------------------------------------------------------------------

def compute_metrics(events, *, request_id: str = "") -> RequestMetrics:
    """Validate ``events`` and compute every per-request metric.

    Raises :class:`metrics.events.EventError` (a ``ValueError``) if the stream
    is malformed -- this function never returns partial results for a bad
    stream.
    """
    req = events if isinstance(events, RequestEvents) else validate_request(
        events, request_id=request_id
    )

    n_confirmed = req.n_confirmed
    duration_ns = req.duration_ns(terminal=True)
    ttf = req.first_token_at()
    start = req.start_at()
    ttf_ns = (ttf - start) if (ttf is not None and start is not None) else None

    ttft_s = ttf_ns / NS_PER_S if ttf_ns is not None else None

    total_throughput_tps = None
    if duration_ns and duration_ns > 0 and n_confirmed > 0:
        total_throughput_tps = n_confirmed / (duration_ns / NS_PER_S)

    # V2 single-stream generation rate: (confirmed - 1) / (last - first token)
    single_stream_tps = None
    if n_confirmed >= 2:
        first_tok = req.first_token_at()
        last_tok = req.last_token_at()
        if first_tok is not None and last_tok is not None:
            gen_ns = last_tok - first_tok
            if gen_ns > 0:
                single_stream_tps = (n_confirmed - 1) / (gen_ns / NS_PER_S)

    intervals = token_intervals_ns(req.events)
    intervals_s = [iv / NS_PER_S for iv in intervals]
    srt = sorted(intervals)

    return RequestMetrics(
        request_id=req.request_id or request_id,
        outcome=req.outcome,
        n_confirmed=n_confirmed,
        duration_ns=duration_ns,
        ttf_ns=ttf_ns,
        ttft_s=ttft_s,
        total_throughput_tps=total_throughput_tps,
        single_stream_tps=single_stream_tps,
        per_token_intervals_ns=intervals,
        per_token_intervals_s=intervals_s,
        p50_ns=percentile(srt, 50),
        p90_ns=percentile(srt, 90),
        p99_ns=percentile(srt, 99),
        percentile_method=PERCENTILE_METHOD,
    )


def compute_metrics_dict(events, **kwargs) -> Dict:
    """Same as :func:`compute_metrics` but returns a plain dict (JSON-ready)."""
    return compute_metrics(events, **kwargs).to_dict()


def summarize(requests: Sequence) -> Dict:
    """Aggregate summary over many requests, for C05/C06 convenience.

    ``requests`` is a sequence of validated streams (or raw event lists, which
    get validated on the way in). Every stream that fails validation raises
    :class:`metrics.events.EventError` -- a bad stream never contributes a
    silently-zeroed number to the aggregate.

    The summary reports, per outcome group (``complete``/``cancelled``/
    ``timeout``) plus an ``"all"`` group:

    - ``n_requests`` / ``n_tokens`` -- request count and total confirmed tokens;
    - ``ttft_ns`` / ``ttft_s`` -- mean first-token latency over requests that
      produced a token (``None`` when the group has none);
    - ``total_throughput_tps`` -- total confirmed tokens / summed request wall
      time (V2 whole-request throughput at the group level);
    - ``per_token_intervals_ns`` -- all token gaps of the group concatenated in
      request order, with P50/P90/P99 (nearest-rank) over the concatenated set.
      Per-request percentiles are meaningless for a one-token request, so the
      quantiles are over every gap in the group.
    """
    per_request: List[RequestMetrics] = [
        r if isinstance(r, RequestMetrics) else compute_metrics(r) for r in requests
    ]

    def _group(items: Sequence[RequestMetrics]) -> Dict:
        n_req = len(items)
        tokens = sum(m.n_confirmed for m in items)
        wall_s = sum(m.duration_ns for m in items if m.duration_ns is not None) / NS_PER_S
        ttfts = [m.ttf_ns for m in items if m.ttf_ns is not None]
        all_intervals: List[int] = []
        for m in items:
            all_intervals.extend(m.per_token_intervals_ns)
        srt = sorted(all_intervals)
        return {
            "n_requests": n_req,
            "n_tokens": tokens,
            "ttft_ns": (sum(ttfts) / len(ttfts)) if ttfts else None,
            "ttft_s": (sum(ttfts) / len(ttfts) / NS_PER_S) if ttfts else None,
            "total_throughput_tps": (tokens / wall_s) if wall_s > 0 else None,
            "per_token_intervals_ns": all_intervals,
            "p50_ns": percentile(srt, 50),
            "p90_ns": percentile(srt, 90),
            "p99_ns": percentile(srt, 99),
            "percentile_method": PERCENTILE_METHOD,
        }

    by_outcome: Dict[str, List[RequestMetrics]] = {}
    for m in per_request:
        key = m.outcome.value if m.outcome is not None else "unknown"
        by_outcome.setdefault(key, []).append(m)

    summary: Dict[str, Dict] = {"all": _group(per_request)}
    for outcome in sorted(Outcome):
        summary[outcome.value] = _group(by_outcome.get(outcome.value, []))
    return summary
