"""
Memory use of this process and of the whole system, read from the Linux kernel.

Layer: drivers
"""

from __future__ import annotations

import logging
import resource
from pathlib import Path
from typing import Final

from jetank.domain.measurement import MemoryUsage

logger = logging.getLogger(__name__)

MEMINFO: Final = Path("/proc/meminfo")
_KIB_PER_MIB: Final = 1024.0


def read_memory_usage(meminfo: Path = MEMINFO) -> MemoryUsage:
    """Peak resident set of this process and ``MemAvailable`` of the system, in MiB.

    Args:
        meminfo: The kernel's memory summary (injectable for tests).

    Returns:
        The usage; ``system_available_mb`` is ``None`` if ``meminfo`` cannot be read or has
        no ``MemAvailable`` line (logged at debug level).
    """
    # ru_maxrss is in KiB on Linux (in bytes on macOS, which this robot never runs).
    peak_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return MemoryUsage(
        process_peak_mb=peak_kib / _KIB_PER_MIB, system_available_mb=_available_mb(meminfo)
    )


def _available_mb(meminfo: Path) -> float | None:
    try:
        lines = meminfo.read_text(encoding="ascii").splitlines()
    except OSError as exc:
        logger.debug("could not read %s: %s", meminfo, exc)
        return None
    for line in lines:
        name, _, value = line.partition(":")
        if name == "MemAvailable":
            fields = value.split()
            if fields and fields[0].isdigit():
                return int(fields[0]) / _KIB_PER_MIB
    logger.debug("no MemAvailable in %s", meminfo)
    return None
