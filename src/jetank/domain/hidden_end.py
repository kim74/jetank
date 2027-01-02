"""
Where the middle of a long toy is once its near end has left the picture.

Layer: domain

Close up, a long toy lying end-on is not wholly in view any more: it runs out of the bottom of the
image, or the detector outlines only a part of it. The middle of what is left then hardly moves
down, and a robot that waits for it to do so drives too far: a cow was gripped by the neck, 5 cm
beyond its body (2027-01-02).

The far end stays in view. How far ahead it and the middle are, each divided by how far it is below
the camera (:func:`~jetank.domain.lie.reach_per_drop`), lie on a straight line while the robot
drives up, whatever their heights and their distance from each other. So the line is learned while
the whole toy is in view, and read off afterwards.
"""

from __future__ import annotations

import statistics
from typing import TYPE_CHECKING, Final

from jetank.domain.approach import line_slope
from jetank.domain.lie import reach_per_drop

if TYPE_CHECKING:
    from jetank.config.reposition import FloorViewConfig
    from jetank.domain.detection import Track

#: A box that reaches farther down may show only a part: the toy is so close that it goes on below
#: the picture, or that its rump is missing from the outline (from 0.86 on, 2027-01-02).
_WHOLE_ABOVE: Final = 0.7
#: Middles farther ahead than this (per cm of height: ~30 cm) are too coarse in the image.
_FARTHEST: Final = 3.5
#: The middle must have come this much closer (~2.5 cm), or the line's slope is a guess.
_MIN_RANGE: Final = 0.35
_MIN_READINGS: Final = 5
#: The far end is at most this many times closer to the camera's height than the middle.
_MAX_SLOPE: Final = 4.0


class HiddenEnd:
    """Learns from whole views of one toy where its middle is, and tells it for cut-off ones.

    Args:
        view: The camera over the floor.
    """

    def __init__(self, view: FloorViewConfig) -> None:
        self._view = view
        self._track_id: int | None = None
        self._middles: list[float] = []
        self._far_ends: list[float] = []

    def complete(self, track: Track) -> Track:
        """``track`` with its aim moved down to the whole toy's middle if its near end is hidden.

        The aim never moves up: that could only make the robot drive farther.
        """
        if track.track_id != self._track_id:
            self.forget()
            self._track_id = track.track_id
        if track.aim is None:
            return track
        far_end = reach_per_drop(track.box.y1, self._view)
        if far_end is None:
            return track
        if track.box.y2 < _WHOLE_ABOVE:
            middle = reach_per_drop(track.aim.y, self._view)
            if middle is not None and middle <= _FARTHEST:
                self._middles.append(middle)
                self._far_ends.append(far_end)
            return track
        middle = self._middle_for(far_end)
        if middle is None:
            return track
        y = max(track.aim.y, _row_of(middle, self._view))
        return track.model_copy(update={"aim": track.aim.model_copy(update={"y": y})})

    def forget(self) -> None:
        """Start over: the robot has moved round the toy, so another end is the far one."""
        self._track_id = None
        self._middles.clear()
        self._far_ends.clear()

    def _middle_for(self, far_end: float) -> float | None:
        middles, far_ends = self._middles, self._far_ends
        if len(middles) < _MIN_READINGS or max(middles) - min(middles) < _MIN_RANGE:
            return None
        slope = line_slope(middles, far_ends)
        if not 1.0 <= slope <= _MAX_SLOPE:
            return None  # no toy on the floor moves like that
        return statistics.fmean(middles) + (far_end - statistics.fmean(far_ends)) / slope


def _row_of(reach: float, view: FloorViewConfig) -> float:
    """The image row with this :func:`reach_per_drop`; 1 if it is below the picture."""
    low, high = 0.0, 1.0
    for _ in range(20):
        row = (low + high) / 2
        there = reach_per_drop(row, view)
        if there is None or there > reach:
            low = row
        else:
            high = row
    return high
