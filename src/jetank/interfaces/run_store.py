"""
Port for keeping what happened in every run.

Layer: interfaces
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from jetank.domain.run_log import RunEvent, RunRecord


@runtime_checkable
class RunStore(Protocol):
    """Every method raises :class:`~jetank.errors.StorageError` if storing or reading fails."""

    def start(self, run: RunRecord, settings_json: str) -> None:
        """Create the run's folder with its record and the settings it uses."""
        ...

    def add(self, run_id: str, event: RunEvent) -> None:
        """Append one event; it is safe on disk even if the power is cut later."""
        ...

    def add_photo(self, run_id: str, name: str, jpeg: bytes) -> bool:
        """Save a photo, unless the disk is getting full; returns whether it was saved."""
        ...

    def update(self, run: RunRecord) -> None:
        """Replace the run's record (its end, or a note)."""
        ...

    def runs(self) -> list[RunRecord]:
        """Every run, oldest first."""
        ...

    def events(self, run_id: str) -> list[RunEvent]:
        """What happened in a run, in order."""
        ...
