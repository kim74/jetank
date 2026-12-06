"""
Port for remembering grasp attempts, one collection per animal (M4 and the grasp learning).

Layer: interfaces
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from jetank.domain.grasp import GraspAttempt


@runtime_checkable
class GraspMemory(Protocol):
    def save(self, attempt: GraspAttempt, jpeg: bytes | None) -> GraspAttempt:
        """Persist ``attempt`` under its animal, with the camera image taken before it.

        Returns:
            The attempt as stored, with ``image_file`` set when an image was saved.

        Raises:
            StorageError: The attempt could not be written, or its ID is already taken.
        """
        ...

    def load(self, animal: str) -> list[GraspAttempt]:
        """Every stored attempt on ``animal``, oldest first; none for an unknown animal.

        Raises:
            StorageError: The attempts cannot be listed.
        """
        ...

    def animals(self) -> list[str]:
        """Names of the animals with stored attempts, sorted.

        Raises:
            StorageError: The memory cannot be listed.
        """
        ...
