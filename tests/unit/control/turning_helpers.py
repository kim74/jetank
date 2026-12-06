"""A simulated robot that turns in place in front of one toy, for turn-rate tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

from jetank.domain.detection import BoundingBox, Track
from jetank.domain.perception import PerceptionSnapshot

if TYPE_CHECKING:
    from jetank.drivers.fake import FakeClock, FakeMotorDriver

#: Horizontal field of view of the simulated camera, in degrees.
FOV_DEG = 100.0


class SpinningWorld:
    """Perception of a robot turning in place, with a toy at a fixed bearing.

    The heading integrates the track speeds: a track power of 1 turns at ``dps_at_full``.
    A new frame is captured every ``frame_period_s``; a toy that leaves the view and comes
    back gets a new track ID, as with the real tracker.

    Args:
        clock: Simulation time.
        motors: Their current speeds turn the robot.
        dps_at_full: Turn rate in degrees per second at full track power.
        toy_bearing_deg: Where the toy is, from the start heading; positive = to the left.
    """

    def __init__(
        self,
        clock: FakeClock,
        motors: FakeMotorDriver,
        dps_at_full: float = 200.0,
        toy_bearing_deg: float = 10.0,
        frame_period_s: float = 1 / 15,
    ) -> None:
        self.clock = clock
        self.motors = motors
        self.dps_at_full = dps_at_full
        self.toy_bearing_deg = toy_bearing_deg
        self.frame_period_s = frame_period_s
        self.heading_deg = 0.0
        self.track_id = 1
        self._in_view = True
        self._updated_s = clock.monotonic()
        self._frame_s = clock.monotonic()
        self._tracks: tuple[Track, ...] = ()
        self._capture()

    def snapshot(self) -> PerceptionSnapshot:
        self._advance()
        now = self.clock.monotonic()
        return PerceptionSnapshot(
            taken_s=now,
            frame_s=self._frame_s,
            analysed_s=self._frame_s,
            tracks=self._tracks,
            max_age_s=0.5,
        )

    def _advance(self) -> None:
        now = self.clock.monotonic()
        # Left turn (positive angular) drives the right track forward: heading grows.
        rate_dps = (self.motors.current.right - self.motors.current.left) / 2 * self.dps_at_full
        self.heading_deg += rate_dps * (now - self._updated_s)
        self._updated_s = now
        while now - self._frame_s >= self.frame_period_s:
            self._frame_s += self.frame_period_s
            self._capture()

    def _capture(self) -> None:
        relative = (self.toy_bearing_deg - self.heading_deg + 180.0) % 360.0 - 180.0
        x = 0.5 - relative / FOV_DEG
        visible = 0.02 <= x <= 0.98
        if visible and not self._in_view:
            self.track_id += 1
        self._in_view = visible
        if not visible:
            self._tracks = ()
            return
        box = BoundingBox(x1=x - 0.02, y1=0.5, x2=x + 0.02, y2=0.6)
        self._tracks = (
            Track(
                track_id=self.track_id,
                label="toy_animal",
                box=box,
                confidence=0.8,
                hits=3,
                first_seen_s=0.0,
                last_seen_s=0.0,
                confirmed=True,
            ),
        )
