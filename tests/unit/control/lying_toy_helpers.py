"""A simulated robot with a toy lying on the floor, seen through the camera geometry.

The toy is a solid ellipsoid, as high as it is wide. Points on it are projected one by one, on a
different route than :mod:`jetank.domain.lie` takes back (camera matrix instead of rays).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from jetank.config.reposition import FloorViewConfig, RepositionConfig
from jetank.domain.detection import BodyShape, BoundingBox, ImagePoint, Track
from jetank.domain.perception import PerceptionSnapshot

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from jetank.drivers.fake import FakeClock, FakeMotorDriver

VIEW = FloorViewConfig()
#: The simulated robot turns around this point behind its front edge.
TURN_CENTRE_CM = RepositionConfig().turn_centre_cm


def ellipsoid(length_cm: float, width_cm: float) -> NDArray[np.float64]:
    """Points (along, across, up) filling a body of this size that lies on the floor."""
    grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, 15)] * 3), axis=-1).reshape(-1, 3)
    inside = grid[(grid**2).sum(axis=1) <= 1.0]
    return inside * [length_cm / 2, width_cm / 2, width_cm / 2] + [0, 0, width_cm / 2]


def project(
    points: NDArray[np.float64], view: FloorViewConfig = VIEW
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Image positions of points (right, ahead of the front edge, up) in cm."""
    right = points[:, 0]
    ahead = points[:, 1] - view.ahead_of_front_cm
    down = view.height_cm - points[:, 2]
    pitch = math.radians(view.pitch_deg)
    depth = ahead * math.cos(pitch) + down * math.sin(pitch)
    below = down * math.cos(pitch) - ahead * math.sin(pitch)
    sideways = np.hypot(right, below)
    share = np.arctan2(sideways, depth) / math.radians(view.fov_deg) / np.maximum(sideways, 1e-9)
    return 0.5 + right * share, 0.5 + below * share * view.aspect


def spread_legs(body: NDArray[np.float64], spread_cm: float) -> NDArray[np.float64]:
    """``body`` plus hind legs: a thin slab across one end, ``spread_cm`` wide.

    With 10 cm on a 10 x 4 cm body, 20, 42 and 60 degrees from end-on look like 50, 62 and 76:
    about what a cow on its back did on 2027-01-02 (52, 52 and 79).
    """
    length, height = np.ptp(body[:, 0]), np.ptp(body[:, 2])
    slab = ellipsoid(2.0, 2.0)[::5]  # fewer points: legs cover less of the image than the body
    legs = slab * [1.0, spread_cm / 2.0, 1.0] + [-0.35 * length, 0, height / 2]
    return np.concatenate([body, legs])


def raised_head(body: NDArray[np.float64], top_cm: float) -> NDArray[np.float64]:
    """``body`` plus a head at its far end that reaches ``top_cm`` above the floor."""
    end = np.array([np.ptp(body[:, 0]) / 2, 0, top_cm - 2.0])
    head = ellipsoid(4.0, 2.0)[::3] + end
    return np.concatenate([body, head])


def toy_points(
    right_cm: float,
    ahead_cm: float,
    axis_deg: float,
    size_cm: tuple[float, float] = (10.0, 5.0),
    legs_cm: float = 0.0,
    head_cm: float = 0.0,
) -> NDArray[np.float64]:
    """A toy at this place relative to the robot, its axis at this heading (left positive)."""
    points = ellipsoid(*size_cm)
    if legs_cm:
        points = spread_legs(points, legs_cm)
    if head_cm:
        points = raised_head(points, head_cm)
    along, across, up = points.T
    angle = math.radians(axis_deg)
    return np.stack(
        [
            right_cm - along * math.sin(angle) + across * math.cos(angle),
            ahead_cm + along * math.cos(angle) + across * math.sin(angle),
            up,
        ],
        axis=1,
    )


def body_at(
    right_cm: float,
    ahead_cm: float,
    axis_deg: float,
    size_cm: tuple[float, float] = (10.0, 5.0),
    legs_cm: float = 0.0,
) -> BodyShape:
    return shape_of(*project(toy_points(right_cm, ahead_cm, axis_deg, size_cm, legs_cm)))


def shape_of(x: NDArray[np.float64], y: NDArray[np.float64]) -> BodyShape:
    """The shape of a body seen as these image points."""
    return BodyShape(
        center=ImagePoint(x=float(x.mean()), y=float(y.mean())),
        var_x=float(x.var()),
        var_y=float(y.var()),
        cov_xy=float(np.cov(x, y, bias=True)[0, 1]),
    )


class LyingToyWorld:
    """Perception of a robot moving round one lying toy.

    Args:
        clock: Simulation time.
        motors: Their current speeds move the robot.
        distance_cm: From the robot's front edge to the toy, straight ahead.
        axis_deg: Heading of the toy's axis as seen at the start; 90 = across.
        dps_at_full / cm_s_at_full: Turn rate and speed at full track power.
        size_cm: The body's length and width.
        legs_cm: How wide its hind legs are spread; 0 = no legs.
        head_cm: How high its head at the far end reaches; 0 = no head.
        partly_outlined: Once the toy reaches below 0.75 of the frame, its outline ends at 0.85,
            as the detector of 2027-01-02 did with a cow close up.
        sees_within_deg: The toy is not recognised farther than this from straight ahead.
        delay_s: How old a frame is when it is delivered: the robot drives on for that long.
        cut_off: A toy partly below the frame is seen as far as it is in the frame, instead of
            not at all.
        arc_share: How well it turns while driving, compared with turning on the spot.
    """

    def __init__(
        self,
        clock: FakeClock,
        motors: FakeMotorDriver,
        distance_cm: float = 50.0,
        axis_deg: float = 90.0,
        dps_at_full: float = 25.0,
        cm_s_at_full: float = 8.4,
        size_cm: tuple[float, float] = (10.0, 4.0),
        legs_cm: float = 0.0,
        arc_share: float = 1.0,
        head_cm: float = 0.0,
        sees_within_deg: float = 180.0,
        delay_s: float = 0.0,
        cut_off: bool = False,
        partly_outlined: bool = False,
    ) -> None:
        self.clock = clock
        self.motors = motors
        self.dps_at_full = dps_at_full
        self.cm_s_at_full = cm_s_at_full
        self.size_cm = size_cm
        self.legs_cm = legs_cm
        self.arc_share = arc_share
        self.head_cm = head_cm
        self.sees_within_deg = sees_within_deg
        self.delay_s = delay_s
        self.cut_off = cut_off
        self._pending: list[tuple[float, tuple[Track, ...]]] = []
        self.partly_outlined = partly_outlined
        self.axis_deg = axis_deg
        self.toy = (0.0, distance_cm + TURN_CENTRE_CM)
        self.x = self.y = self.heading_deg = 0.0
        self.closest_cm = self.toy[1]
        self.driven_cm = 0.0
        self.visible = True
        self._updated_s = self._frame_s = self._captured_s = clock.monotonic()
        self._tracks = self._capture()

    def snapshot(self) -> PerceptionSnapshot:
        self._advance()
        return PerceptionSnapshot(
            taken_s=self.clock.monotonic(),
            frame_s=self._frame_s,
            analysed_s=self._frame_s,
            tracks=self._tracks,
            max_age_s=0.5,
        )

    def toy_seen_from_robot(self) -> tuple[float, float]:
        """(right, ahead of the front edge) in cm."""
        dx, dy = self.toy[0] - self.x, self.toy[1] - self.y
        h = math.radians(self.heading_deg)
        right = dx * math.cos(h) + dy * math.sin(h)
        return right, -dx * math.sin(h) + dy * math.cos(h) - TURN_CENTRE_CM

    def off_end_on_deg(self) -> float:
        """True angle between the toy's axis and the line from the robot's middle to it."""
        sight = -math.degrees(math.atan2(self.toy[0] - self.x, self.toy[1] - self.y))
        return abs((self.axis_deg - sight + 90.0) % 180.0 - 90.0)

    def whole_middle_y(self) -> float:
        """Where the middle of the whole toy is in the image, below the frame or not."""
        return float(self._project()[1].mean())

    def _project(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        right, ahead = self.toy_seen_from_robot()
        axis = self.axis_deg - self.heading_deg
        return project(toy_points(right, ahead, axis, self.size_cm, self.legs_cm, self.head_cm))

    def _advance(self) -> None:
        now = self.clock.monotonic()
        dt, self._updated_s = now - self._updated_s, now
        left, right = self.motors.current.left, self.motors.current.right
        share = self.arc_share if left + right else 1.0
        self.heading_deg += (right - left) / 2 * self.dps_at_full * share * dt
        forward = (left + right) / 2 * self.cm_s_at_full * dt
        self.driven_cm += abs(forward)
        self.x -= forward * math.sin(math.radians(self.heading_deg))
        self.y += forward * math.cos(math.radians(self.heading_deg))
        self.closest_cm = min(
            self.closest_cm, math.hypot(self.toy[0] - self.x, self.toy[1] - self.y)
        )
        if now - self._captured_s >= 1 / 15:
            self._captured_s = now
            self._pending.append((now, self._capture()))
        while self._pending and now - self._pending[0][0] >= self.delay_s - 1e-9:
            self._frame_s, self._tracks = self._pending.pop(0)

    def _capture(self) -> tuple[Track, ...]:
        ahead = self.toy_seen_from_robot()[1]
        if not self.visible or ahead < VIEW.ahead_of_front_cm + 1.0:
            return ()
        if abs(math.degrees(math.atan2(self.toy_seen_from_robot()[0], ahead))) > (
            self.sees_within_deg
        ):
            return ()
        x, y = self._project()
        whole = True
        if self.partly_outlined and y.max() > 0.75:
            x, y = x[y <= 0.85], y[y <= 0.85]
            if len(y) == 0:
                return ()
        if self.cut_off and y.max() > 1.0:
            x, y, whole = x[y <= 1.0], y[y <= 1.0], False
            if len(y) == 0:
                return ()
        if x.min() < 0.0 or x.max() > 1.0 or y.min() < 0.0 or y.max() > 1.0:
            return ()
        body = shape_of(x, y)
        return (
            Track(
                track_id=1,
                label="toy_animal",
                box=BoundingBox(x1=x.min(), y1=y.min(), x2=x.max(), y2=y.max() if whole else 1.0),
                confidence=0.8,
                hits=3,
                first_seen_s=0.0,
                last_seen_s=self._captured_s,
                confirmed=True,
                aim=body.center,
                body=body,
            ),
        )
