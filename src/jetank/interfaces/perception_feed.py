"""
Port the behaviour reads to know what the robot sees: tracks, floor, age and faults.

Layer: interfaces

Filled today by the camera model running in its own thread. A stale or failed result offers
no target (see :attr:`~jetank.domain.perception.PerceptionSnapshot.targets`), so a behaviour
that only acts on targets stops by itself when perception stops.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from jetank.domain.perception import PerceptionSnapshot


@runtime_checkable
class PerceptionFeed(Protocol):
    def snapshot(self) -> PerceptionSnapshot:
        """The newest result, with its age as of now. Never blocks; safe from any thread."""
        ...
