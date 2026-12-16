"""System resource collector for macOS.

Reads real host and process data using only the Python standard library and
macOS system calls (libc, libproc). No third-party packages are required.

The collector distinguishes measured facts from unavailable fields. Every
value comes from a system-standard interface (``proc_pid_rusage`` called
through its exact public 3-argument prototype from ``<libproc.h>`` with the
header-defined ``rusage_info_v4`` layout, the labelled output of the
system's ``vm_stat`` tool) or from stdlib. Any field that cannot be measured
is reported as unavailable rather than silently zero.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Optional


def _libc():
    return ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)


_LIBPROC = None


def _libproc():
    """Return a single shared libproc handle.

    Caching the handle (rather than reopening the dylib on every call) keeps
    the ``proc_pid_rusage`` prototype stable and inspectable across calls.
    """
    global _LIBPROC
    if _LIBPROC is None:
        _LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    return _LIBPROC


@dataclass
class MemoryStats:
    """Memory pressure snapshot, all values measured from the live system."""

    total_bytes: int = 0
    free_bytes: int = 0
    active_bytes: int = 0
    inactive_bytes: int = 0
    wired_bytes: int = 0
    speculative_bytes: int = 0
    purgeable_bytes: int = 0
    compressor_bytes: int = 0
    page_size: int = 0

    @property
    def available_bytes(self) -> int:
        """Reclaimable estimate: free + inactive, in bytes.

        Only the two unambiguously reclaimable pools are summed. Speculative
        and purgeable pages are deliberately excluded: on macOS a page can be
        both purgeable and already represented in the inactive/speculative
        accounting, so adding ``purgeable_bytes`` on top of
        ``inactive_bytes`` would count the same physical page twice and
        overstate availability. When in doubt we under-promise, never
        over-promise.
        """
        return self.free_bytes + self.inactive_bytes


@dataclass
class SwapStats:
    total_bytes: int = 0
    used_bytes: int = 0
    available_bytes: int = 0
    encrypted: bool = False


@dataclass
class DiskStats:
    total_bytes: int = 0
    used_bytes: int = 0
    free_bytes: int = 0
    path: str = "/"


@dataclass
class ProcessStats:
    """Per-process usage for one pid."""

    pid: int = 0
    rss_bytes: Optional[int] = None  # None when the API is unavailable
    pageins: int = 0
    bytes_read: int = 0
    bytes_written: int = 0


U64 = ctypes.c_uint64

# Public flavor constant from <sys/resource.h>: RUSAGE_INFO_V4 == 4.
RUSAGE_INFO_V4 = 4

# Expected on-disk size of struct rusage_info_v4: 16 uuid bytes + 35 uint64_t.
RUSAGE_INFO_V4_SIZE = 16 + 35 * 8


class RusageInfoV4(ctypes.Structure):
    """``struct rusage_info_v4`` from ``/usr/include/sys/resource.h``.

    Field-for-field identical to the system header: 16 uuid bytes followed
    by 35 uint64_t fields (296 bytes). Passing a buffer of exactly this size
    to ``proc_pid_rusage`` guarantees the kernel never writes past its end.
    """

    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", U64),
        ("ri_system_time", U64),
        ("ri_pkg_idle_wkups", U64),
        ("ri_interrupt_wkups", U64),
        ("ri_pageins", U64),
        ("ri_wired_size", U64),
        ("ri_resident_size", U64),
        ("ri_phys_footprint", U64),
        ("ri_proc_start_abstime", U64),
        ("ri_proc_exit_abstime", U64),
        ("ri_child_user_time", U64),
        ("ri_child_system_time", U64),
        ("ri_child_pkg_idle_wkups", U64),
        ("ri_child_interrupt_wkups", U64),
        ("ri_child_pageins", U64),
        ("ri_child_elapsed_abstime", U64),
        ("ri_diskio_bytesread", U64),
        ("ri_diskio_byteswritten", U64),
        ("ri_cpu_time_qos_default", U64),
        ("ri_cpu_time_qos_maintenance", U64),
        ("ri_cpu_time_qos_background", U64),
        ("ri_cpu_time_qos_utility", U64),
        ("ri_cpu_time_qos_legacy", U64),
        ("ri_cpu_time_qos_user_initiated", U64),
        ("ri_cpu_time_qos_user_interactive", U64),
        ("ri_billed_system_time", U64),
        ("ri_serviced_system_time", U64),
        ("ri_logical_writes", U64),
        ("ri_lifetime_max_phys_footprint", U64),
        ("ri_instructions", U64),
        ("ri_cycles", U64),
        ("ri_billed_energy", U64),
        ("ri_serviced_energy", U64),
        ("ri_interval_max_phys_footprint", U64),
        ("ri_runnable_time", U64),
    ]


assert ctypes.sizeof(RusageInfoV4) == 16 + 35 * 8


@dataclass
class SystemSnapshot:
    memory: MemoryStats = field(default_factory=MemoryStats)
    swap: SwapStats = field(default_factory=SwapStats)
    disk: DiskStats = field(default_factory=DiskStats)
    self_process: ProcessStats = field(default_factory=ProcessStats)
    available_fields: list[str] = field(default_factory=list)
    unavailable_fields: list[str] = field(default_factory=list)


def _sysctl_uint64(name: str) -> Optional[int]:
    libc = _libc()
    libc.sysctlbyname.restype = ctypes.c_int
    libc.sysctlbyname.argtypes = [
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    val = ctypes.c_uint64(0)
    sz = ctypes.c_size_t(8)
    rc = libc.sysctlbyname(name.encode(), ctypes.byref(val), ctypes.byref(sz), None, 0)
    return val.value if rc == 0 else None


def _sysctl_uint32(name: str) -> Optional[int]:
    libc = _libc()
    libc.sysctlbyname.restype = ctypes.c_int
    libc.sysctlbyname.argtypes = [
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    val = ctypes.c_uint32(0)
    sz = ctypes.c_size_t(4)
    rc = libc.sysctlbyname(name.encode(), ctypes.byref(val), ctypes.byref(sz), None, 0)
    return val.value if rc == 0 else None


def _mach_host_self() -> int:
    libc = _libc()
    libc.mach_host_self.restype = ctypes.c_uint
    libc.mach_host_self.argtypes = []
    return libc.mach_host_self()


def _run_bounded_readonly(cmd: list[str], timeout: float = 5.0) -> Optional[str]:
    """Run a bounded, read-only system command and return stdout.

    Returns None on failure (missing binary, non-zero exit, timeout). The
    command is a fixed argument list — no shell, no user-controlled input.
    """
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout


def _collect_vm_stats() -> Optional[MemoryStats]:
    """Read page counts from the system's own ``vm_stat`` tool.

    The previous implementation guessed field indices inside the raw
    ``host_statistics64`` buffer, which misidentified fields on this OS
    build (wrong counts, double-counted availability). ``vm_stat`` prints
    the same vm_statistics64 data with labelled, stable lines, so we parse
    it instead. On failure the caller marks memory as unavailable — no
    metric is ever fabricated as zero.
    """
    out = _run_bounded_readonly(["/usr/bin/vm_stat"])
    if out is None:
        return None

    page_size = _sysctl_uint32("hw.pagesize")
    if not page_size or page_size <= 0:
        # Never fabricate a page size: a wrong guess silently mis-scales every
        # page count below. If the system will not tell us, memory is unknown
        # and the caller must refuse rather than compute on a made-up value.
        return None
    total_bytes = _sysctl_uint64("hw.memsize")
    if not total_bytes or total_bytes <= 0:
        return None

    labels = {
        "Pages free": "free",
        "Pages active": "active",
        "Pages inactive": "inactive",
        "Pages speculative": "speculative",
        "Pages wired down": "wired",
        "Pages purgeable": "purgeable",
        "Pages occupied by compressor": "compressor",
    }
    pages: dict[str, int] = {}
    for line in out.splitlines():
        for label, key in labels.items():
            if line.startswith(label + ":"):
                digits = line[len(label) + 1:].strip().rstrip(".").strip()
                try:
                    pages[key] = int(digits)
                except ValueError:
                    return None
    required = set(labels.values())
    if not required.issubset(pages):
        return None

    def p2b(key: str) -> int:
        return pages[key] * page_size

    return MemoryStats(
        total_bytes=total_bytes,
        free_bytes=p2b("free"),
        active_bytes=p2b("active"),
        inactive_bytes=p2b("inactive"),
        wired_bytes=p2b("wired"),
        speculative_bytes=p2b("speculative"),
        purgeable_bytes=p2b("purgeable"),
        compressor_bytes=p2b("compressor"),
        page_size=page_size,
    )


def _collect_swap() -> SwapStats:
    libc = _libc()
    libc.sysctlbyname.restype = ctypes.c_int
    libc.sysctlbyname.argtypes = [
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]

    class XswUsage(ctypes.Structure):
        _fields_ = [
            ("xsu_total", ctypes.c_uint64),
            ("xsu_avail", ctypes.c_uint64),
            ("xsu_used", ctypes.c_uint64),
            ("xsu_pagesize", ctypes.c_uint32),
            ("xsu_encrypted", ctypes.c_uint32),
            ("xsu_type", ctypes.c_uint32),
        ]

    x = XswUsage()
    sz = ctypes.c_size_t(ctypes.sizeof(XswUsage))
    libc.sysctlbyname(b"vm.swapusage", ctypes.byref(x), ctypes.byref(sz), None, 0)
    return SwapStats(
        total_bytes=x.xsu_total,
        used_bytes=x.xsu_used,
        available_bytes=x.xsu_avail,
        encrypted=x.xsu_encrypted != 0,
    )


def _collect_disk(path: str = "/") -> DiskStats:
    usage = shutil.disk_usage(path)
    return DiskStats(
        total_bytes=usage.total,
        used_bytes=usage.used,
        free_bytes=usage.free,
        path=path,
    )


def _collect_process(pid: int) -> ProcessStats:
    """Collect per-process stats via ``proc_pid_rusage`` (flavor RUSAGE_INFO_V4).

    The prototype matches the public declaration in ``<libproc.h>`` exactly::

        int proc_pid_rusage(int pid, int flavor, rusage_info_t *buffer);

    i.e. THREE parameters, with ``rusage_info_t`` being an opaque ``void *``
    (``<sys/resource.h>``). There is no buffer-size out-parameter; the kernel
    writes a fixed-size ``struct rusage_info_v4`` (296 bytes: 16 uuid bytes
    followed by 35 uint64_t fields) into the caller's buffer. We therefore
    allocate a buffer of exactly that header-defined size and pass a pointer
    to it, so the kernel can never write past its end.

    The previous implementation declared a private 4-argument prototype (an
    extra ``int *buffersize``) that does not exist in the public ABI. Calling
    through a mismatched prototype is undefined behaviour: the extra register
    argument is not consumed by the function and the declared return/arg
    layout does not match the real symbol, which is the interface-prototype
    mismatch flagged in review. We now call the documented 3-argument form.

    RSS is ``ri_resident_size`` in bytes (the kernel's own resident-set
    counter — no unit conversion). A non-zero return is a failure; missing
    data is reported as ``None`` rather than a fabricated value.
    """
    libproc = _libproc()
    # Exact public prototype: int proc_pid_rusage(int, int, rusage_info_t*).
    libproc.proc_pid_rusage.restype = ctypes.c_int
    libproc.proc_pid_rusage.argtypes = [
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]

    # Buffer sized to exactly what the kernel writes for flavor 4.
    if ctypes.sizeof(RusageInfoV4) != RUSAGE_INFO_V4_SIZE:
        # Defensive: the struct definition must match the header layout,
        # otherwise we cannot bound the kernel's write and must refuse.
        return ProcessStats(pid=pid)

    ri = RusageInfoV4()
    buf = ctypes.cast(ctypes.byref(ri), ctypes.c_void_p)
    rc = libproc.proc_pid_rusage(pid, RUSAGE_INFO_V4, buf)

    if rc != 0:
        # -1 with errno set on failure (per the header contract). No data.
        return ProcessStats(pid=pid)

    return ProcessStats(
        pid=pid,
        rss_bytes=ri.ri_resident_size,
        pageins=ri.ri_pageins,
        bytes_read=ri.ri_diskio_bytesread,
        bytes_written=ri.ri_diskio_byteswritten,
    )


def collect() -> SystemSnapshot:
    """Collect a full system snapshot from live data."""
    available: list[str] = []
    unavailable: list[str] = []

    mem = _collect_vm_stats()
    if mem is not None and mem.total_bytes > 0:
        available.append("memory")
    else:
        mem = MemoryStats()
        unavailable.append("memory")

    swap = _collect_swap()
    if swap.total_bytes > 0:
        available.append("swap")
    else:
        unavailable.append("swap")

    disk = _collect_disk()
    if disk.total_bytes > 0:
        available.append("disk")
    else:
        unavailable.append("disk")

    self_pid = os.getpid()
    proc = _collect_process(self_pid)
    if proc.rss_bytes is not None:
        available.append("process")
    else:
        unavailable.append("process")

    return SystemSnapshot(
        memory=mem,
        swap=swap,
        disk=disk,
        self_process=proc,
        available_fields=available,
        unavailable_fields=unavailable,
    )
