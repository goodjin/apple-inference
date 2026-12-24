"""Monotonic per-request event stream for serving measurements (card C02).

C02 defines the *event vocabulary* the whole milestone measures: every request
produces a small sequence of timestamped events, and all later cards (C05
baseline, C06 audit) recompute metrics from exactly these events. This module
only records and validates them; it never measures, never touches a clock, and
never runs inference (see ``metrics/__init__.py``).

Time units
----------
All timestamps are **monotonic nanoseconds since an arbitrary local epoch**
(monotonic-nanoseconds, as from ``monotonic_ns``), never wall-clock and never a
raw device
counter: they are durations, so the epoch is irrelevant. One nanosecond is the
only supported unit for the ``t`` field; :func:`RequestEvents.duration_ns` and
the metric layer derive seconds by dividing by 1e9. If you only have a raw
device counter, convert it to a monotonic clock first -- the module never
silently mixes the two.

Event kinds
-----------
Per request, in the only order :func:`validate_request` accepts:

``request_start``
    required, exactly once; the request was received (enqueued).
``prefill_end``
    optional; the whole prompt was processed once. It is informational -- the
    required order anchors are start, first token, tokens, end.
``first_token``
    the first visible output token was confirmed. At most once, and only after
    ``request_start``.
``token``
    one output token was confirmed, with ``count = n`` meaning the n-th
    (1-based) token of the request. ``n`` must strictly increase; the first
    ``token`` event may carry ``n = 1`` together with ``first_token``.
``request_end``
    exactly once as the terminal event, with ``outcome`` in
    ``{"complete", "cancelled", "timeout"}`` (see ``Outcome``). It may appear
    without any token (e.g. a cancelled request) but never before
    ``request_start``.
``request_cancelled`` / ``request_timeout``
    legacy terminal aliases of ``request_end`` with ``outcome`` cancelled /
    timeout; ``request_end`` always wins as the terminal kind.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional


class EventKind(str, Enum):
    """The event vocabulary (see module docstring)."""

    REQUEST_START = "request_start"
    PREFILL_END = "prefill_end"
    FIRST_TOKEN = "first_token"
    TOKEN = "token"
    REQUEST_END = "request_end"
    REQUEST_CANCELLED = "request_cancelled"
    REQUEST_TIMEOUT = "request_timeout"


class Outcome(str, Enum):
    """Terminal outcome recorded on ``request_end``."""

    COMPLETE = "complete"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"


#: Terminal kinds; exactly one may end a request.
TERMINAL_KINDS = frozenset(
    {EventKind.REQUEST_END, EventKind.REQUEST_CANCELLED, EventKind.REQUEST_TIMEOUT}
)

#: Legacy terminal kind -> outcome it implies.
TERMINAL_OUTCOME = {
    EventKind.REQUEST_CANCELLED: Outcome.CANCELLED,
    EventKind.REQUEST_TIMEOUT: Outcome.TIMEOUT,
}


class EventError(ValueError):
    """Invalid event stream: malformed, non-monotonic, or out of order.

    Subclass of ``ValueError`` so callers can catch either. The message always
    names the offending position in the stream.
    """


@dataclass(frozen=True)
class RequestEvent:
    """One event in a per-request monotonic event stream.

    Attributes
    ----------
    kind:
        :class:`EventKind` value.
    t:
        Monotonic timestamp in **nanoseconds** (see module docstring).
    n:
        Token index for ``token`` events (1-based: ``n = 1`` is the first
        token). ``None`` for non-token events.
    count:
        Number of tokens confirmed in this event (1 for ``first_token``/``token``,
        0 for the rest). Defaults to 1 for ``first_token``/``token`` and 0
        otherwise, so a serialized token event never loses its count.
    outcome:
        :class:`Outcome` for terminal events, else ``None``.
    extra:
        Free-form additional fields (``request_id``, engine name, sample id).
        Never used for validation; kept for provenance only.
    """

    kind: EventKind
    t: int
    n: Optional[int] = None
    count: Optional[int] = None
    outcome: Optional[Outcome] = None
    extra: Dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if not isinstance(self.kind, EventKind):
            # Tolerate string input; Enum would have failed at construction.
            object.__setattr__(self, "kind", EventKind(self.kind))
        if isinstance(self.outcome, str) and self.outcome is not None:
            object.__setattr__(self, "outcome", Outcome(self.outcome))
        if self.count is None:
            default = 1 if self.kind in (EventKind.FIRST_TOKEN, EventKind.TOKEN) else 0
            object.__setattr__(self, "count", default)

    def to_dict(self) -> Dict[str, Any]:
        """Flatten to the JSON-ready dict form (``kind``/``outcome`` as strings)."""
        obj: Dict[str, Any] = {
            "kind": self.kind.value,
            "t": self.t,
            "n": self.n,
            "count": self.count,
        }
        if self.outcome is not None:
            obj["outcome"] = self.outcome.value
        if self.extra:
            obj["extra"] = dict(self.extra)
        return obj


@dataclass(frozen=True)
class RequestEvents:
    """A validated per-request event stream.

    Construct via :func:`make_request` (checks invariants eagerly) or
    :func:`validate_request` on an existing list.
    """

    events: List[RequestEvent]
    request_id: str = ""

    def __len__(self) -> int:
        return len(self.events)

    def __iter__(self):
        return iter(self.events)

    @property
    def kind_counts(self) -> Dict[str, int]:
        """How often each event kind occurs in this stream."""
        counts: Dict[str, int] = {}
        for e in self.events:
            counts[e.kind.value] = counts.get(e.kind.value, 0) + 1
        return counts

    @property
    def outcome(self) -> Optional[Outcome]:
        """Terminal outcome, or ``None`` if the stream never terminated."""
        for e in reversed(self.events):
            if e.kind is EventKind.REQUEST_END:
                return e.outcome
            if e.kind is EventKind.REQUEST_CANCELLED:
                return Outcome.CANCELLED
            if e.kind is EventKind.REQUEST_TIMEOUT:
                return Outcome.TIMEOUT
        return None

    @property
    def n_confirmed(self) -> int:
        """Total number of tokens this stream says were confirmed.

        The token index ``n`` on ``first_token``/``token`` events is 1-based and
        strictly increasing, so the highest ``n`` seen is the confirmed count.
        If no event carries an ``n`` (only ``first_token`` with no ``n``), its
        ``count`` is used. A request that never reached a token has
        ``n_confirmed == 0``.
        """
        max_n = 0
        saw_token = False
        for e in self.events:
            if e.kind in (EventKind.FIRST_TOKEN, EventKind.TOKEN):
                if e.n is not None:
                    max_n = max(max_n, e.n)
                    saw_token = True
        if saw_token:
            return max_n
        # Fallback: sum counts (first_token only, no n).
        total = 0
        for e in self.events:
            if e.kind in (EventKind.FIRST_TOKEN, EventKind.TOKEN):
                total += e.count
        return total

    def first_token_at(self) -> Optional[int]:
        """Timestamp of the first ``first_token`` event, else ``None``."""
        for e in self.events:
            if e.kind is EventKind.FIRST_TOKEN:
                return e.t
        return None

    def token_events(self) -> List[RequestEvent]:
        return [e for e in self.events if e.kind is EventKind.TOKEN]

    def duration_ns(self, terminal: bool = True) -> Optional[int]:
        """Wall span of the request in ns.

        ``terminal=True`` (default) measures arrival -> terminal event
        (``request_end``/cancelled/timeout), i.e. the whole request lifetime;
        ``terminal=False`` measures arrival -> last token confirmation, i.e. the
        generation window only. Both return ``None`` without a start.
        """
        start = self.start_at()
        if start is None:
            return None
        if terminal:
            end = self.end_at()
        else:
            end = self.last_token_at()
        if end is None:
            return None
        return end - start

    def start_at(self) -> Optional[int]:
        for e in self.events:
            if e.kind is EventKind.REQUEST_START:
                return e.t
        return None

    def end_at(self) -> Optional[int]:
        for e in reversed(self.events):
            if e.kind in TERMINAL_KINDS:
                return e.t
        return None

    def last_token_at(self) -> Optional[int]:
        ts = [e.t for e in self.events if e.kind in (EventKind.TOKEN, EventKind.FIRST_TOKEN)]
        return ts[-1] if ts else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "events": [e.to_dict() for e in self.events],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise EventError(msg)


def validate_request(events, *, request_id: str = "") -> RequestEvents:
    """Validate a per-request event stream and return it as :class:`RequestEvents`.

    Raises :class:`EventError` (a ``ValueError``) on:

    * empty stream, unknown event kind, or a terminal ``kind`` without the
      matching ``outcome``;
    * timestamps not strictly increasing (equal timestamps on two events are
      non-monotonic for a duration-measuring stream);
    * duplicate ``request_start``, a second ``first_token``, or a terminal
      event appearing before ``request_start``;
    * a ``token`` event whose ``n`` is not a positive integer, not strictly
      increasing, or more than ``count`` ahead of the previous ``n``;
    * more than one terminal event, or a token event after a terminal event
      (a request is over once it ends, cancels, or times out).

    This function is pure: it reads only its argument, never a clock, the
    network, or any global state.
    """
    evs = list(events)
    _require(len(evs) > 0, "empty event stream: a request needs at least one event")

    seen_start = False
    seen_first_token = False
    seen_terminal = False
    prev_n = 0
    prev_t: Optional[int] = None
    n_terminal = 0

    for i, raw in enumerate(evs):
        _require(isinstance(raw, RequestEvent), f"event[{i}]: not a RequestEvent ({type(raw).__name__})")
        e = raw

        if prev_t is not None:
            _require(
                e.t > prev_t,
                f"event[{i}] ({e.kind.value}): non-monotonic timestamp {e.t} after {prev_t}",
            )
        prev_t = e.t

        if e.kind in TERMINAL_KINDS:
            n_terminal += 1
            _require(
                n_terminal == 1,
                f"event[{i}] ({e.kind.value}): duplicate terminal event",
            )
            _require(
                seen_start,
                f"event[{i}] ({e.kind.value}): terminal event before request_start",
            )
            if e.kind is EventKind.REQUEST_END:
                _require(
                    isinstance(e.outcome, Outcome),
                    f"event[{i}] (request_end): outcome must be one of "
                    f"{sorted(o.value for o in Outcome)}",
                )
            seen_terminal = True
            continue

        _require(not seen_terminal, f"event[{i}] ({e.kind.value}): event after terminal event")

        if e.kind is EventKind.REQUEST_START:
            _require(not seen_start, f"event[{i}] (request_start): duplicate")
            seen_start = True
        elif e.kind is EventKind.FIRST_TOKEN:
            _require(not seen_first_token, f"event[{i}] (first_token): duplicate")
            seen_first_token = True
            _require(
                e.count >= 1,
                f"event[{i}] (first_token): count must be >= 1, got {e.count}",
            )
            # first_token confirms token #1, so its n (if given) must be 1;
            # a later token event must then continue from 1.
            if e.n is not None:
                _require(
                    e.n == 1,
                    f"event[{i}] (first_token): n must be 1 (first token), got {e.n}",
                )
            prev_n = 1
        elif e.kind is EventKind.TOKEN:
            _require(
                isinstance(e.n, int) and e.n > 0,
                f"event[{i}] (token): n must be a positive integer, got {e.n!r}",
            )
            _require(e.n > prev_n, f"event[{i}] (token): n={e.n} does not increase after {prev_n}")
            _require(
                e.n - prev_n <= e.count,
                f"event[{i}] (token): n jumped to {e.n} but count is {e.count}",
            )
            _require(e.count >= 1, f"event[{i}] (token): count must be >= 1, got {e.count}")
            prev_n = e.n

    _require(seen_start, "missing request_start")
    return RequestEvents(events=evs, request_id=request_id)


def make_request(events, *, request_id: str = "") -> RequestEvents:
    """Validate then return; convenience alias of :func:`validate_request`."""
    return validate_request(events, request_id=request_id)
