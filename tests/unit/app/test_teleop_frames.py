"""The newest-frame snapshot that teleop's grasp teacher and scene recorder use."""

from __future__ import annotations

import contextlib

import numpy as np

from jetank.app.teleop_command import _fresh_frame
from jetank.config.settings import CameraConfig, JetankSettings
from jetank.domain.models import Frame
from jetank.drivers.fake import FakeClock, FakeFrameSource
from jetank.errors import CameraError

SETTINGS = JetankSettings(camera=CameraConfig(stall_timeout_s=1.0))


def frame(timestamp_s: float) -> Frame:
    return Frame(image=np.zeros((2, 2, 3), dtype=np.uint8), timestamp_s=timestamp_s)


def test_offers_the_newest_frame_while_it_is_fresh() -> None:
    clock = FakeClock(5.0)
    newest = frame(5.0)
    source = FakeFrameSource([newest])
    fresh = _fresh_frame(source, clock, SETTINGS)
    assert fresh() is None  # nothing captured yet
    source.next_frame(None, 0.0)
    assert fresh() is newest
    clock.advance(1.01)
    assert fresh() is None  # the camera has stalled: the old frame must not be recorded


def test_failed_camera_offers_nothing() -> None:
    source = FakeFrameSource([CameraError("loose cable")])
    fresh = _fresh_frame(source, FakeClock(), SETTINGS)
    with contextlib.suppress(CameraError):
        source.next_frame(None, 0.0)
    assert fresh() is None
