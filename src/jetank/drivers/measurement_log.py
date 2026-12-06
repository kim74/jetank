"""
Measurement results as a JSON-lines file: one :class:`MeasurementResult` per line.

Layer: drivers

Results are only ever appended, so earlier sessions are kept and can be compared (e.g. carpet
against hard floor, or a newly trained model against the old one).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Final

from pydantic import ValidationError

from jetank.domain.measurement import MeasurementResult
from jetank.errors import StorageError

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

#: Name of the results file inside the measurement directory.
RESULTS_FILE: Final = "perception.jsonl"


class MeasurementLog:
    """Appends results to, and reads them from, ``<directory>/perception.jsonl``.

    Args:
        directory: Created on the first append if needed.
    """

    def __init__(self, directory: Path) -> None:
        self._path = directory / RESULTS_FILE

    @property
    def path(self) -> Path:
        """The results file."""
        return self._path

    def append(self, result: MeasurementResult) -> None:
        """Add one result at the end of the file.

        Raises:
            StorageError: The file cannot be written.
        """
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as file:
                file.write(result.model_dump_json() + "\n")
        except OSError as exc:
            raise StorageError(f"could not write {self._path}: {exc}") from exc

    def load_all(self) -> list[MeasurementResult]:
        """Every result in the file, oldest first; empty if there is no file yet.

        Lines that are not valid results are skipped with a warning.

        Raises:
            StorageError: The file exists but cannot be read.
        """
        try:
            lines = self._path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return []
        except OSError as exc:
            raise StorageError(f"could not read {self._path}: {exc}") from exc
        results: list[MeasurementResult] = []
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                results.append(MeasurementResult.model_validate_json(line))
            except ValidationError as exc:
                logger.warning(
                    "%s:%d is not a measurement result, skipped: %s", self._path, number, exc
                )
        return results
