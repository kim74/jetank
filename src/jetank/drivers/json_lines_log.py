"""
Results as a JSON-lines file: one pydantic model per line, only ever appended.

Layer: drivers

Earlier sessions are kept and can be compared (e.g. carpet against hard floor, or a newly
trained model against the old one).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from jetank.errors import StorageError

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

M = TypeVar("M", bound=BaseModel)


class JsonLinesLog(Generic[M]):
    """Appends models of one type to, and reads them from, a JSON-lines file.

    Args:
        path: The file; its directory is created on the first append if needed.
        model: Type of every line.
        description: What one line is, for warnings (e.g. ``measurement result``).
    """

    def __init__(self, path: Path, model: type[M], description: str) -> None:
        self._path = path
        self._model = model
        self._description = description

    @property
    def path(self) -> Path:
        """The results file."""
        return self._path

    def append(self, result: M) -> None:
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

    def load_all(self) -> list[M]:
        """Every result in the file, oldest first; empty if there is no file yet.

        Lines that do not parse as the model are skipped with a warning.

        Raises:
            StorageError: The file exists but cannot be read.
        """
        try:
            lines = self._path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return []
        except OSError as exc:
            raise StorageError(f"could not read {self._path}: {exc}") from exc
        results: list[M] = []
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                results.append(self._model.model_validate_json(line))
            except ValidationError as exc:
                logger.warning(
                    "%s:%d is not a %s, skipped: %s", self._path, number, self._description, exc
                )
        return results
