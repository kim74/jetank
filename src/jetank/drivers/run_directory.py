"""
Runs as folders: ``<root>/<run_id>/`` with ``run.json``, ``events.jsonl``, ``settings.json`` and
``photos/``.

Layer: drivers

Run IDs are restricted to digits and dashes, so none can lead outside ``root``.
"""

from __future__ import annotations

import logging
import shutil
from typing import TYPE_CHECKING, Final

from pydantic import ValidationError

from jetank.domain.records import is_record_id
from jetank.domain.run_log import RunEvent, RunRecord
from jetank.drivers.json_lines_log import JsonLinesLog
from jetank.errors import RecordNotFoundError, StorageError

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

_RECORD: Final = "run.json"


class RunDirectory:
    """:class:`~jetank.interfaces.RunStore` backed by a directory with a folder per run.

    Args:
        root: Where the run folders are; created with the first run.
        min_free_mb: No photos are saved while less than this is free on the disk.
    """

    def __init__(self, root: Path, min_free_mb: float) -> None:
        self._root = root
        self._min_free_bytes = min_free_mb * 1e6

    def start(self, run: RunRecord, settings_json: str) -> None:
        folder = self._folder(run.run_id)
        try:
            (folder / "photos").mkdir(parents=True)
            (folder / "settings.json").write_text(settings_json, encoding="utf-8")
        except OSError as exc:
            raise StorageError(f"could not create {folder}: {exc}") from exc
        self.update(run)

    def add(self, run_id: str, event: RunEvent) -> None:
        self._events(run_id).append(event)

    def add_photo(self, run_id: str, name: str, jpeg: bytes) -> bool:
        path = self._folder(run_id) / "photos" / name
        try:
            if shutil.disk_usage(path.parent).free < self._min_free_bytes:
                return False
            path.write_bytes(jpeg)
        except OSError as exc:
            raise StorageError(f"could not save {path}: {exc}") from exc
        return True

    def update(self, run: RunRecord) -> None:
        path = self._folder(run.run_id) / _RECORD
        temporary = path.with_name(f"{_RECORD}.tmp")
        try:
            temporary.write_text(run.model_dump_json(indent=2), encoding="utf-8")
            temporary.replace(path)
        except OSError as exc:
            raise StorageError(f"could not write {path}: {exc}") from exc

    def runs(self) -> list[RunRecord]:
        found = []
        try:
            paths = sorted(self._root.glob(f"*/{_RECORD}"))
        except OSError as exc:
            raise StorageError(f"could not list {self._root}: {exc}") from exc
        for path in paths:
            try:
                found.append(RunRecord.model_validate_json(path.read_bytes()))
            except (OSError, ValidationError) as exc:
                logger.warning("skipping unreadable run %s: %s", path.parent.name, exc)
        return sorted(found, key=lambda run: run.started_at)

    def events(self, run_id: str) -> list[RunEvent]:
        return self._events(run_id).load_all()

    def _events(self, run_id: str) -> JsonLinesLog[RunEvent]:
        return JsonLinesLog(self._folder(run_id) / "events.jsonl", RunEvent, "run event")

    def _folder(self, run_id: str) -> Path:
        if not is_record_id(run_id):
            raise RecordNotFoundError(f"no run {run_id!r}")
        return self._root / run_id
