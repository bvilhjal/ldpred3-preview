"""Small, dependency-free memory probes and guards for the package's run-time
worker budgets and preflights."""

from __future__ import annotations

import math
import os
import sys


GIB = 1024 ** 3


if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    class _ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    # ctypes caches ``windll.<dll>.<function>`` objects process-wide, and
    # another module setting its own Structure type in that shared function's
    # ``argtypes`` would invalidate our pointer. Private WINFUNCTYPE wrappers
    # keep each ABI signature isolated.
    _get_current_process = ctypes.WINFUNCTYPE(wintypes.HANDLE)(
        ("GetCurrentProcess", ctypes.windll.kernel32))
    _get_process_memory_info = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HANDLE,
        ctypes.POINTER(_ProcessMemoryCounters), wintypes.DWORD)(
            ("GetProcessMemoryInfo", ctypes.windll.psapi))


def _windows_self_working_set_bytes():
    """Return this process's ``(current, peak)`` working-set bytes."""
    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not _get_process_memory_info(
            _get_current_process(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)


def _darwin_self_rss_bytes():
    """Return this process's current resident bytes via ``proc_pidinfo``."""
    import ctypes

    class ProcTaskInfo(ctypes.Structure):
        _fields_ = [
            ("virtual_size", ctypes.c_uint64),
            ("resident_size", ctypes.c_uint64),
            ("total_user", ctypes.c_uint64),
            ("total_system", ctypes.c_uint64),
            ("threads_user", ctypes.c_uint64),
            ("threads_system", ctypes.c_uint64),
            ("detail", ctypes.c_int32 * 12),
        ]

    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    libproc.proc_pidinfo.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.c_void_p, ctypes.c_int,
    ]
    libproc.proc_pidinfo.restype = ctypes.c_int
    info = ProcTaskInfo()
    size = ctypes.sizeof(info)
    copied = libproc.proc_pidinfo(
        os.getpid(), 4, 0, ctypes.byref(info), size)  # PROC_PIDTASKINFO = 4
    if copied != size:
        raise OSError("proc_pidinfo did not return PROC_PIDTASKINFO")
    return int(info.resident_size)


def self_current_rss_bytes():
    """Return this process's current resident memory in bytes."""
    try:
        with open("/proc/self/statm") as fh:
            resident_pages = int(fh.read().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, FileNotFoundError, IndexError, OSError, ValueError):
        pass
    if os.name == "nt":
        current, _ = _windows_self_working_set_bytes()
        return current
    if sys.platform == "darwin":
        return _darwin_self_rss_bytes()
    raise RuntimeError("cannot read current process RSS on this platform")


def _windows_physical_memory_bytes():
    """Installed physical memory via ``GlobalMemoryStatusEx``, or ``None``.

    Windows has no ``os.sysconf``, and every caller treats ``None`` as "cannot
    tell, allow the run", so without this the guards would silently pass.
    """
    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    try:
        # Private WINFUNCTYPE wrapper, isolated like the counters above (the
        # default windll restype would also truncate the return value).
        _global_status = ctypes.WINFUNCTYPE(
            wintypes.BOOL, ctypes.POINTER(_MemoryStatusEx))(
                ("GlobalMemoryStatusEx", ctypes.windll.kernel32))
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(status)
        if not _global_status(ctypes.byref(status)):
            return None
        total = int(status.ullTotalPhys)
    except (AttributeError, OSError, ValueError):
        return None
    return total if total > 0 else None


def physical_memory_bytes():
    """Return installed physical memory in bytes, or ``None`` if unavailable.

    POSIX ``sysconf`` works on both Linux and macOS and avoids adding psutil just
    for a memory preflight.  Windows has neither, so it goes through
    ``GlobalMemoryStatusEx``.  Callers deliberately fall back to running when
    the host total cannot be determined.
    """
    if os.name == "nt":
        return _windows_physical_memory_bytes()
    try:
        pages = int(os.sysconf("SC_PHYS_PAGES"))
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    total = pages * page_size
    return total if total > 0 else None


def _parse_memory_bytes(text, *, default_unit="b"):
    """Parse a memory size from Slurm, cgroup, or ``LDPRED3_MEMORY_BYTES``.

    Suffixes ``K``, ``M``, ``G``, and ``T`` are binary. Bare integers use
    ``default_unit``: ``b`` for bytes (cgroup, ``LDPRED3_MEMORY_BYTES``) and
    ``m`` for Slurm's megabyte convention. ``max`` / ``unlimited`` mean no
    limit.
    """
    if text is None:
        return None
    raw = str(text).strip().replace(" ", "")
    if not raw or raw.lower() in ("max", "unlimited", "-1"):
        return None
    if len(raw) >= 2 and raw[-1] in "bB" and raw[-2] in "kKmMgGtT":
        raw = raw[:-1]
    suffixes = {
        "b": 1, "k": 1024, "m": 1024 ** 2, "g": 1024 ** 3, "t": 1024 ** 4,
    }
    unit = default_unit.lower()
    if raw[-1:].lower() in suffixes:
        unit = raw[-1].lower()
        raw = raw[:-1]
    if unit not in suffixes:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if value <= 0.0:
        return None
    return int(value * suffixes[unit])


def _cgroup_memory_bytes():
    """Hard memory limit from the process cgroup, or ``None`` if unlimited."""
    paths = []
    try:
        with open("/proc/self/cgroup") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                # v2: ``0::/job/...``; v1: ``memory:/job/...``.
                parts = line.split(":")
                if len(parts) < 3:
                    continue
                controllers, rel = parts[1], parts[2]
                rel = rel.lstrip("/")
                if controllers == "" or "memory" in controllers.split(","):
                    base = ("/sys/fs/cgroup" if controllers == ""
                            else "/sys/fs/cgroup/memory")
                    paths.append(os.path.join(base, rel, "memory.max"))
                    paths.append(os.path.join(
                        base, rel, "memory.limit_in_bytes"))
    except OSError:
        pass
    paths.extend((
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ))
    seen = set()
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        try:
            with open(path) as fh:
                raw = fh.read().strip()
        except OSError:
            continue
        parsed = _parse_memory_bytes(raw, default_unit="b")
        if parsed is None:
            continue
        # cgroup v1 reports a huge sentinel when the controller is unlimited.
        if parsed >= (1 << 62):
            continue
        return parsed
    return None


def _slurm_memory_bytes():
    """Job memory from Slurm environment variables, or ``None``."""
    for key in ("SLURM_MEM_PER_NODE", "SLURM_JOB_MEM"):
        parsed = _parse_memory_bytes(os.environ.get(key), default_unit="m")
        if parsed:
            return parsed
    per_cpu = _parse_memory_bytes(os.environ.get("SLURM_MEM_PER_CPU"),
                                  default_unit="m")
    if not per_cpu:
        return None
    ncpus = (os.environ.get("SLURM_CPUS_PER_TASK")
             or os.environ.get("SLURM_JOB_CPUS_PER_NODE"))
    if not ncpus:
        return None
    digits = "".join(ch if ch.isdigit() else " " for ch in ncpus).split()
    if not digits:
        return None
    n = int(digits[0])
    return per_cpu * n if n > 0 else None


def available_memory_bytes():
    """Bytes this process may use: cgroup/Slurm allocation, not host RAM.

    A 128 GiB Slurm job on a 1–2 TiB node must budget against 128 GiB.
    ``LDPRED3_MEMORY_BYTES`` overrides the probe. Falls back to installed
    physical memory when no allocation limit is exposed.
    """
    override = _parse_memory_bytes(os.environ.get("LDPRED3_MEMORY_BYTES"),
                                   default_unit="b")
    if override:
        return override
    candidates = []
    for value in (_slurm_memory_bytes(), _cgroup_memory_bytes(),
                  physical_memory_bytes()):
        if value:
            candidates.append(value)
    return min(candidates) if candidates else None


def dosage_matrix_bytes(n_samples, n_variants):
    """Bytes of a C-contiguous float32 samples-by-variants dosage matrix."""
    return int(n_samples) * int(n_variants) * 4


def memory_guard_reason(required_bytes, physical_bytes, fraction, *, label,
                        pool="physical RAM"):
    """Explain why an allocation is unsafe, or return ``None`` when allowed.

    ``fraction=0`` explicitly disables the guard.  This pure decision helper is
    separate from host probing so its boundary behaviour is easy to test.
    ``pool`` names the quantity ``physical_bytes`` came from, so a cgroup or
    Slurm budget is not reported as installed RAM.
    """
    fraction = float(fraction)
    if not 0 <= fraction <= 1:
        raise ValueError("memory fraction must be between 0 and 1")
    if fraction == 0 or physical_bytes is None:
        return None
    required_bytes = int(required_bytes)
    physical_bytes = int(physical_bytes)
    budget = int(physical_bytes * fraction)
    if required_bytes <= budget:
        return None
    return (
        f"{label} {required_bytes / GIB:.2f} GiB exceeds the "
        f"{budget / GIB:.2f} GiB budget ({fraction:.0%} of "
        f"{physical_bytes / GIB:.2f} GiB {pool})"
    )


def env_fraction(name, default):
    """Read a memory/disk guard fraction from the environment, validated.

    The one parser behind every ``LDPRED3_*_MEMORY_FRACTION`` switch: a number
    in ``[0, 1]``, where ``0`` disables the guard. A malformed or out-of-range
    value raises a ``ValueError`` that names the variable, rather than a bare
    float() complaint or an anonymous "memory fraction" error from the guard.
    """
    try:
        fraction = float(os.environ.get(name, default))
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number between 0 and 1") from None
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return fraction


def capped_workers(per_block, ncores, *, fraction, label, too_large,
                   resident_bytes=0):
    """Largest safe worker count up to ``ncores``, plus the guard's reason.

    Each worker holds ``per_block`` bytes on top of ``resident_bytes``.
    Returns ``(ncores, None)`` when the request fits available memory, else
    ``(allowed, reason)``. When not even one worker fits, raises
    ``MemoryError(too_large(reason))``: a block is not divisible.
    """
    available = available_memory_bytes()
    reason = memory_guard_reason(
        resident_bytes + per_block * ncores, available, fraction,
        label=label, pool="available memory")
    if reason is None:
        return ncores, None
    allowed = max(0, int(int(available) * fraction) - resident_bytes) // per_block
    if allowed < 1:
        raise MemoryError(too_large(reason))
    return min(ncores, allowed), reason
