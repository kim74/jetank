"""A simulated robot with the drop-off's marker standing in front of it."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from tests.unit.control.lying_toy_helpers import LyingToyWorld, project

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from jetank.domain.detection import Track


def marker_points(
    right_cm: float, ahead_cm: float, turned_deg: float = 0.0, side_cm: float = 12.0
) -> NDArray[np.float64]:
    """The edge of an upright marker, 3 cm above the floor, seen squarely at ``turned_deg`` 0."""
    edge = np.linspace(-side_cm / 2, side_cm / 2, 9)
    across, up = (grid.ravel() for grid in np.meshgrid(edge, edge))
    angle = math.radians(turned_deg)
    return np.stack(
        [
            right_cm + across * math.cos(angle),
            ahead_cm + across * math.sin(angle),
            3.0 + side_cm / 2 + up,
        ],
        axis=1,
    )


class DropOffWorld(LyingToyWorld):
    """:class:`LyingToyWorld` with a marker at the toy's place instead of the toy."""

    def _project(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        right, ahead = self.toy_seen_from_robot()
        return project(marker_points(right, ahead, -self.heading_deg))

    def _capture(self) -> tuple[Track, ...]:
        plain = {"label": "drop_off", "aim": None, "body": None}
        return tuple(track.model_copy(update=plain) for track in super()._capture())
