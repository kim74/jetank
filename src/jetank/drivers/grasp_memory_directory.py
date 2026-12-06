"""
Grasp attempts as files: ``<root>/<animal>/<record_id>.json`` plus ``.jpg``.

Layer: drivers

Animal names are :data:`~jetank.domain.records.LabelName` (letters, digits, spaces, ``-`` and
``_``), so a name cannot leave ``root``. See :mod:`jetank.drivers.record_files` for how the
files are written.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter, ValidationError

from jetank.domain.grasp import GraspAttempt
from jetank.domain.records import LabelName
from jetank.drivers import record_files
from jetank.drivers.record_files import TRASH_DIRECTORY
from jetank.errors import StorageError

if TYPE_CHECKING:
    from pathlib import Path

_KIND: Final = "grasp attempt"
_ANIMAL: Final[TypeAdapter[str]] = TypeAdapter(LabelName)


class GraspMemoryDirectory:
    """:class:`~jetank.interfaces.GraspMemory` backed by a directory with a folder per animal.

    Args:
        root: Where the animal folders are; created on the first save.
    """

    def __init__(self, root: Path) -> None:
        self._root = root

    @property
    def root(self) -> Path:
        return self._root

    def save(self, attempt: GraspAttempt, jpeg: bytes | None) -> GraspAttempt:
        return record_files.save_new(self._root / attempt.animal, attempt, jpeg, _KIND)

    def load(self, animal: str) -> list[GraspAttempt]:
        try:
            name = _ANIMAL.validate_python(animal)
        except ValidationError:
            return []  # not a name any attempt could have been saved under
        return record_files.load_all(self._root / name, GraspAttempt, _KIND)

    def animals(self) -> list[str]:
        if not self._root.exists():
            return []
        try:
            return sorted(
                path.name
                for path in self._root.iterdir()
                if path.is_dir() and path.name != TRASH_DIRECTORY
            )
        except OSError as exc:
            raise StorageError(f"could not list {self._root}: {exc}") from exc
