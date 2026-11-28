from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

import pytest

from jetank.drivers.fake import FakeCamera
from jetank.drivers.frame_grabber import FrameGrabber
from jetank.drivers.system_clock import SystemClock
from jetank.errors import CameraError, DriverClosedError
from jetank.interfaces import FrameSource

if TYPE_CHECKING:
    from jetank.domain.models import Frame


class ScriptedCamera(FakeCamera):
    """Fake camera that can hang (``hang_after``) or fail (``fail_after``) after N frames."""

    def __init__(self, hang_after: int | None = None, fail_after: int | None = None) -> None:
        super().__init__(8, 6, SystemClock())
        self._hang_after = hang_after
        self._fail_after = fail_after
        self.hanging = threading.Event()
        self.release = threading.Event()

    def read(self) -> Frame:
        if self._fail_after is not None and self.frames_read >= self._fail_after:
            raise CameraError("camera returned no frame")
        if self._hang_after is not None and self.frames_read >= self._hang_after:
            self.hanging.set()
            self.release.wait(5)
        return super().read()


def number(frame: Frame) -> int:
    """The fake camera writes its frame counter into the red channel."""
    return int(frame.image[0, 0, 2])


def test_is_a_frame_source() -> None:
    assert isinstance(FrameGrabber(FakeCamera(8, 6, SystemClock())), FrameSource)


def test_hands_out_ever_newer_frames() -> None:
    with FrameGrabber(FakeCamera(8, 6, SystemClock()), min_period_s=0.005) as frames:
        first = frames.next_frame(None, 5)
        assert first is not None
        second = frames.next_frame(first, 5)
        assert second is not None
        assert number(second) > number(first)
        latest = frames.latest()
        assert latest is not None
        assert number(latest) >= number(second)


def test_latest_is_none_before_the_first_frame() -> None:
    camera = ScriptedCamera(hang_after=0)
    frames = FrameGrabber(camera).start()
    try:
        assert camera.hanging.wait(5)
        assert frames.latest() is None
    finally:
        camera.release.set()
        frames.close()


def test_slow_reader_skips_to_the_newest_frame() -> None:
    camera = FakeCamera(8, 6, SystemClock())
    with FrameGrabber(camera, min_period_s=0.005) as frames:
        first = frames.next_frame(None, 5)
        assert first is not None
        time.sleep(0.1)  # a slow consumer: about 20 frames go by
        newest = frames.next_frame(first, 5)
        assert newest is not None
        assert number(newest) - number(first) > 1


def test_captures_without_any_reader() -> None:
    camera = FakeCamera(8, 6, SystemClock())
    with FrameGrabber(camera, min_period_s=0.005):
        time.sleep(0.1)
    assert camera.frames_read > 1


def test_period_limits_the_read_rate() -> None:
    camera = FakeCamera(8, 6, SystemClock())
    with FrameGrabber(camera, min_period_s=0.05):
        time.sleep(0.25)
    assert camera.frames_read <= 7  # ~5 at 20 fps; an unthrottled fake reads thousands


def test_hung_camera_times_out_readers_with_the_last_frame_kept() -> None:
    camera = ScriptedCamera(hang_after=1)
    frames = FrameGrabber(camera).start()
    try:
        first = frames.next_frame(None, 5)
        assert first is not None
        assert camera.hanging.wait(5)
        started = time.monotonic()
        assert frames.next_frame(first, 0.05) is None
        assert time.monotonic() - started < 1.0
        assert frames.latest() is first  # old: readers judge its age by the timestamp
        assert not frames.failed
        camera.release.set()  # the camera comes back
        assert frames.next_frame(first, 5) is not None
    finally:
        camera.release.set()
        frames.close()


def test_close_does_not_wait_long_for_a_hung_read() -> None:
    camera = ScriptedCamera(hang_after=0)
    frames = FrameGrabber(camera, join_timeout_s=0.05).start()
    try:
        assert camera.hanging.wait(5)
        started = time.monotonic()
        frames.close()
        assert time.monotonic() - started < 1.0
    finally:
        camera.release.set()


def test_failed_camera_raises_for_every_reader_and_stays_failed() -> None:
    camera = ScriptedCamera(fail_after=2)
    with FrameGrabber(camera) as frames:
        deadline = time.monotonic() + 5
        while not frames.failed and time.monotonic() < deadline:
            time.sleep(0.005)
        assert frames.failed
        with pytest.raises(CameraError, match="camera failed"):
            frames.next_frame(None, 5)
        with pytest.raises(CameraError, match="camera failed"):
            frames.latest()
        assert camera.frames_read == 2  # no retries


def test_unexpected_camera_error_counts_as_a_failure() -> None:
    class Broken(FakeCamera):
        def read(self) -> Frame:
            raise RuntimeError("cv2.error stand-in")

    with (
        FrameGrabber(Broken(8, 6, SystemClock())) as frames,
        pytest.raises(CameraError, match=r"cv2\.error stand-in"),
    ):
        frames.next_frame(None, 5)


def test_close_wakes_a_waiting_reader() -> None:
    camera = ScriptedCamera(hang_after=0)
    frames = FrameGrabber(camera).start()
    errors: list[BaseException] = []

    def reader() -> None:
        try:
            frames.next_frame(None, 5)
        except DriverClosedError as exc:
            errors.append(exc)

    thread = threading.Thread(target=reader)
    try:
        assert camera.hanging.wait(5)
        thread.start()
        time.sleep(0.05)
        frames.close()
        thread.join(1)
        assert not thread.is_alive()
        assert len(errors) == 1
    finally:
        camera.release.set()


def test_closed_grabber_refuses_use_and_close_is_idempotent() -> None:
    frames = FrameGrabber(FakeCamera(8, 6, SystemClock()))
    frames.close()
    frames.close()
    with pytest.raises(DriverClosedError):
        frames.start()
    with pytest.raises(DriverClosedError):
        frames.latest()
    with pytest.raises(DriverClosedError):
        frames.next_frame(None, 0)


def test_camera_closed_under_a_read_during_shutdown_is_not_a_failure() -> None:
    class ClosedUnderRead(ScriptedCamera):
        def read(self) -> Frame:
            self.hanging.set()
            self.release.wait(5)
            raise DriverClosedError("camera is closed")

    camera = ClosedUnderRead()
    frames = FrameGrabber(camera, join_timeout_s=0.0).start()
    assert camera.hanging.wait(5)
    frames.close()  # stop first, as teleop does; then the owner closes the camera
    camera.release.set()
    assert not frames.failed


def test_start_returns_the_grabber_and_may_be_repeated() -> None:
    frames = FrameGrabber(FakeCamera(8, 6, SystemClock()), min_period_s=0.005)
    try:
        assert frames.start() is frames
        assert frames.start() is frames
        assert frames.next_frame(None, 5) is not None
    finally:
        frames.close()


@pytest.mark.parametrize(("period", "join"), [(-0.1, 0.5), (0.0, -1.0)])
def test_negative_timings_are_rejected(period: float, join: float) -> None:
    with pytest.raises(ValueError, match="negative"):
        FrameGrabber(FakeCamera(8, 6, SystemClock()), min_period_s=period, join_timeout_s=join)
