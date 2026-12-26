"""A simulated robot driving on the floor toward one toy, for approach tests."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from jetank.domain.detection import BoundingBox, Track
from jetank.domain.perception import PerceptionSnapshot

if TYPE_CHECKING:
    from jetank.drivers.fake import FakeClock, FakeMotorDriver

#: Top edge of the toy's box at distance d (cm) from the front edge: 0.35 + 4.8 / d fits the
#: measurements of 2026-12-06 (search pose, carpet) within 0.01 from 15 to 30 cm.
TOP_HORIZON = 0.35
TOP_SCALE_CM = 4.8
#: Horizontal field of view of the simulated camera, in degrees.
FOV_DEG = 117.0
#: Where a toy straight ahead appears (measured 0.42-0.47).
STRAIGHT_X = 0.43


def top_at(distance_cm: float) -> float:
    """Top edge of the toy's box at ``distance_cm``."""
    return min(0.95, TOP_HORIZON + TOP_SCALE_CM / distance_cm)


class DrivingWorld:
    """Perception of a robot driving on a flat floor with one toy on it.

    The robot's pose integrates the track speeds: both tracks at power 1 drive
    ``cm_s_at_full`` forward; opposite at power 1 turn ``dps_at_full``. Below ``dead_power``
    the tracks do not move (carpet). A frame is captured every ``frame_period_s``; the toy
    is visible while it is in the field of view and at least ``min_cm`` ahead.

    Args:
        clock: Simulation time.
        motors: Their current speeds move the robot.
        distance_cm: Start distance from the front edge to the toy.
        bearing_deg: Where the toy is from the start heading; positive = to the left.
    """

    def __init__(
        self,
        clock: FakeClock,
        motors: FakeMotorDriver,
        distance_cm: float = 60.0,
        bearing_deg: float = 0.0,
        cm_s_at_full: float = 40.0,
        dps_at_full: float = 50.0,
        dead_power: float = 0.0,
        frame_period_s: float = 1 / 15,
        min_cm: float = 3.0,
    ) -> None:
        self.clock = clock
        self.motors = motors
        self.cm_s_at_full = cm_s_at_full
        self.dps_at_full = dps_at_full
        self.dead_power = dead_power
        self.frame_period_s = frame_period_s
        self.min_cm = min_cm
        # Robot at the origin heading along +y; the toy at its bearing and distance.
        self.x_cm = 0.0
        self.y_cm = 0.0
        self.heading_deg = 0.0
        self.toy_x_cm = -distance_cm * math.sin(math.radians(bearing_deg))
        self.toy_y_cm = distance_cm * math.cos(math.radians(bearing_deg))
        self.driven_cm = 0.0
        self.reversed_cm = 0.0
        self._updated_s = clock.monotonic()
        self._frame_s = clock.monotonic()
        self._tracks: tuple[Track, ...] = ()
        self._capture()

    def snapshot(self) -> PerceptionSnapshot:
        self._advance()
        return PerceptionSnapshot(
            taken_s=self.clock.monotonic(),
            frame_s=self._frame_s,
            analysed_s=self._frame_s,
            tracks=self._tracks,
            max_age_s=0.5,
        )

    def distance_cm(self) -> float:
        """Distance from the robot's front edge to the toy."""
        return math.hypot(self.toy_x_cm - self.x_cm, self.toy_y_cm - self.y_cm)

    def bearing_deg(self) -> float:
        """Toy's direction relative to the heading; positive = to the left."""
        absolute = math.degrees(math.atan2(-(self.toy_x_cm - self.x_cm), self.toy_y_cm - self.y_cm))
        return (absolute - self.heading_deg + 180.0) % 360.0 - 180.0

    def _power(self, value: float) -> float:
        return 0.0 if abs(value) < self.dead_power else value

    def _advance(self) -> None:
        now = self.clock.monotonic()
        dt = now - self._updated_s
        self._updated_s = now
        left = self._power(self.motors.current.left)
        right = self._power(self.motors.current.right)
        forward_cm = (left + right) / 2 * self.cm_s_at_full * dt
        if forward_cm < 0:
            self.reversed_cm -= forward_cm
        self.heading_deg += (right - left) / 2 * self.dps_at_full * dt
        heading = math.radians(self.heading_deg)
        self.x_cm -= forward_cm * math.sin(heading)
        self.y_cm += forward_cm * math.cos(heading)
        self.driven_cm += abs(forward_cm)
        while now - self._frame_s >= self.frame_period_s:
            self._frame_s += self.frame_period_s
            self._capture()

    def _capture(self) -> None:
        x = STRAIGHT_X - self.bearing_deg() / FOV_DEG
        distance = self.distance_cm()
        if not 0.02 <= x <= 0.98 or distance < self.min_cm:
            self._tracks = ()
            return
        top = top_at(distance)
        box = BoundingBox(x1=x - 0.04, y1=top, x2=x + 0.04, y2=min(1.0, top + 0.4))
        self._tracks = (
            Track(
                track_id=1,
                label="toy_animal",
                box=box,
                confidence=0.8,
                hits=3,
                first_seen_s=0.0,
                last_seen_s=self._frame_s,
                confirmed=True,
            ),
        )
