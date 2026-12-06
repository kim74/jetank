"""
Perception measurement results as a JSON-lines file: one :class:`MeasurementResult` per line.

Layer: drivers
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from jetank.domain.measurement import MeasurementResult
from jetank.drivers.json_lines_log import JsonLinesLog

if TYPE_CHECKING:
    from pathlib import Path

#: Name of the results file inside the measurement directory.
RESULTS_FILE: Final = "perception.jsonl"


class MeasurementLog(JsonLinesLog[MeasurementResult]):
    """Appends results to, and reads them from, ``<directory>/perception.jsonl``.

    Args:
        directory: Created on the first append if needed.
    """

    def __init__(self, directory: Path) -> None:
        super().__init__(directory / RESULTS_FILE, MeasurementResult, "measurement result")
