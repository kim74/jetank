from __future__ import annotations

from typing import TYPE_CHECKING

from jetank.drivers.system_memory import read_memory_usage

if TYPE_CHECKING:
    from pathlib import Path


def test_reads_available_memory_and_the_process_peak(tmp_path: Path) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:        7834512 kB\nMemFree:          812340 kB\nMemAvailable:    3145728 kB\n",
        encoding="ascii",
    )
    usage = read_memory_usage(meminfo)
    assert usage.system_available_mb == 3072.0
    assert usage.process_peak_mb > 0


def test_missing_or_odd_meminfo_gives_no_available_memory(tmp_path: Path) -> None:
    assert read_memory_usage(tmp_path / "missing").system_available_mb is None
    odd = tmp_path / "meminfo"
    odd.write_text("MemTotal: 1 kB\nMemAvailable: lots\n", encoding="ascii")
    assert read_memory_usage(odd).system_available_mb is None
