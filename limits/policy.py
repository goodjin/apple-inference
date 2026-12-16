"""Admission policy for resource allocation.

Card A06: decide whether a new load may be admitted based on the system
snapshot, an explicit projected peak, rollback headroom and current pressure.
When in doubt, refuse.

Simulated inputs (projected peak, headroom) are kept strictly separate from
measured system data. Insufficient or invalid simulated data is rejected —
no real stress test is performed and no process is stopped.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .collector import SystemSnapshot


class AdmissionVerdict(Enum):
    ADMIT = "admit"
    REFUSE = "refuse"
    REJECT = "reject"  # invalid input


@dataclass
class AdmissionRequest:
    """Simulated request for a new load.

    All values are simulated inputs, not measured system data.
    """

    projected_peak_bytes: int = 0
    rollback_headroom_bytes: int = 0
    label: str = ""


@dataclass
class AdmissionResult:
    verdict: AdmissionVerdict
    reason: str
    measured_available_bytes: int = 0
    projected_peak_bytes: int = 0
    rollback_headroom_bytes: int = 0


def _memory_pressure_ratio(snapshot: SystemSnapshot) -> float:
    """Return 0.0 (no pressure) to 1.0+ (severe pressure).

    Based on measured memory: how much of the total is consumed by
    active + wired + compressor (non-reclaimable).
    """
    mem = snapshot.memory
    if mem.total_bytes <= 0:
        return 1.0  # unknown → worst case
    non_reclaimable = mem.active_bytes + mem.wired_bytes + mem.compressor_bytes
    return non_reclaimable / mem.total_bytes


def _swap_pressure_ratio(snapshot: SystemSnapshot) -> float:
    """Return 0.0 (no swap used) to 1.0+ (swap exhausted)."""
    swap = snapshot.swap
    if swap.total_bytes <= 0:
        return 0.0
    return swap.used_bytes / swap.total_bytes


def _disk_pressure_ratio(snapshot: SystemSnapshot) -> float:
    """Return 0.0 (plenty) to 1.0+ (nearly full)."""
    disk = snapshot.disk
    if disk.total_bytes <= 0:
        return 1.0
    return disk.used_bytes / disk.total_bytes


def evaluate(
    snapshot: SystemSnapshot,
    request: AdmissionRequest,
) -> AdmissionResult:
    """Evaluate an admission request against the measured system state.

    Rules (applied in order; first failure wins):
    1. Reject invalid inputs (negative or zero peak/headroom).
    2. Refuse if measured memory data is unavailable.
    3. Refuse if projected peak exceeds available memory.
    4. Refuse if rollback headroom exceeds available memory.
    5. Refuse if memory pressure is above 0.85.
    6. Refuse if swap pressure is above 0.90.
    7. Refuse if disk pressure is above 0.95.
    8. Otherwise admit.

    The projected peak must fit within the available memory *after* reserving
    the rollback headroom. In other words:
        projected_peak + rollback_headroom <= available_memory
    """
    # Rule 1: reject invalid inputs
    if request.projected_peak_bytes <= 0:
        return AdmissionResult(
            verdict=AdmissionVerdict.REJECT,
            reason="projected_peak_bytes must be positive",
            projected_peak_bytes=request.projected_peak_bytes,
        )
    if request.rollback_headroom_bytes < 0:
        return AdmissionResult(
            verdict=AdmissionVerdict.REJECT,
            reason="rollback_headroom_bytes must be non-negative",
            projected_peak_bytes=request.projected_peak_bytes,
            rollback_headroom_bytes=request.rollback_headroom_bytes,
        )

    # Rule 2: refuse if measured data is unavailable (missing metric is
    # never treated as zero availability — conservatively refuse instead)
    for field in ("memory", "swap", "disk", "process"):
        if field in snapshot.unavailable_fields:
            return AdmissionResult(
                verdict=AdmissionVerdict.REFUSE,
                reason=f"{field} data unavailable; refusing to admit",
                projected_peak_bytes=request.projected_peak_bytes,
                rollback_headroom_bytes=request.rollback_headroom_bytes,
            )

    available = snapshot.memory.available_bytes
    peak = request.projected_peak_bytes
    headroom = request.rollback_headroom_bytes

    # Rule 3: refuse if peak alone exceeds available
    if peak > available:
        return AdmissionResult(
            verdict=AdmissionVerdict.REFUSE,
            reason=f"projected peak {peak} exceeds available {available}",
            measured_available_bytes=available,
            projected_peak_bytes=peak,
            rollback_headroom_bytes=headroom,
        )

    # Rule 4: refuse if peak + headroom exceeds available
    if peak + headroom > available:
        return AdmissionResult(
            verdict=AdmissionVerdict.REFUSE,
            reason=(
                f"projected peak {peak} + rollback headroom {headroom} "
                f"exceeds available {available}"
            ),
            measured_available_bytes=available,
            projected_peak_bytes=peak,
            rollback_headroom_bytes=headroom,
        )

    # Rule 5: refuse if memory pressure is high
    mem_pressure = _memory_pressure_ratio(snapshot)
    if mem_pressure > 0.85:
        return AdmissionResult(
            verdict=AdmissionVerdict.REFUSE,
            reason=f"memory pressure {mem_pressure:.2f} exceeds 0.85",
            measured_available_bytes=available,
            projected_peak_bytes=peak,
            rollback_headroom_bytes=headroom,
        )

    # Rule 6: refuse if swap pressure is high
    swap_pressure = _swap_pressure_ratio(snapshot)
    if swap_pressure > 0.90:
        return AdmissionResult(
            verdict=AdmissionVerdict.REFUSE,
            reason=f"swap pressure {swap_pressure:.2f} exceeds 0.90",
            measured_available_bytes=available,
            projected_peak_bytes=peak,
            rollback_headroom_bytes=headroom,
        )

    # Rule 7: refuse if disk pressure is high
    disk_pressure = _disk_pressure_ratio(snapshot)
    if disk_pressure > 0.95:
        return AdmissionResult(
            verdict=AdmissionVerdict.REFUSE,
            reason=f"disk pressure {disk_pressure:.2f} exceeds 0.95",
            measured_available_bytes=available,
            projected_peak_bytes=peak,
            rollback_headroom_bytes=headroom,
        )

    # Rule 8: admit
    return AdmissionResult(
        verdict=AdmissionVerdict.ADMIT,
        reason=(
            f"available {available}, peak {peak}, headroom {headroom}, "
            f"mem_pressure {mem_pressure:.2f}, swap_pressure {swap_pressure:.2f}, "
            f"disk_pressure {disk_pressure:.2f}"
        ),
        measured_available_bytes=available,
        projected_peak_bytes=peak,
        rollback_headroom_bytes=headroom,
    )
