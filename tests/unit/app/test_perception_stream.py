from __future__ import annotations

import asyncio
import contextlib
import json
from typing import TYPE_CHECKING

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from jetank.app import perception_wiring
from jetank.app.perception_stream import PerceptionStream
from jetank.app.teleop_server import TeleopServer, load_page
from jetank.config.settings import DriveConfig, JetankSettings, TeleopConfig
from jetank.control.drive import DriveController
from jetank.control.teleop import TeleopSession
from jetank.domain.perception import PerceptionSnapshot
from jetank.drivers.fake import FakeFrameSource, FakeMotorDriver, FakePerceptionFeed
from jetank.drivers.system_clock import SystemClock
from jetank.errors import InferenceError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

CONFIG = TeleopConfig(host="127.0.0.1", port=0, tick_period_s=0.01)


def run_with(stream: PerceptionStream | None, body: Callable[[int], Awaitable[None]]) -> None:
    async def main() -> None:
        drive = DriveController(FakeMotorDriver(), SystemClock(), DriveConfig())
        session = TeleopSession(drive, clock=SystemClock())
        server = TeleopServer(session, CONFIG, b"page", None, stream)
        ready: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        task = asyncio.create_task(server.serve(on_ready=ready.set_result))
        port = await asyncio.wait_for(ready, 5)
        try:
            await body(port)
        finally:
            server.request_stop()
            await asyncio.wait_for(task, 5)

    asyncio.run(main())


def test_viewer_gets_periodic_perception_messages() -> None:
    feed = FakePerceptionFeed(
        PerceptionSnapshot(taken_s=5.0, frame_s=4.98, analysed_s=4.99, max_age_s=0.5)
    )
    stream = PerceptionStream(feed, period_s=0.01)

    async def body(port: int) -> None:
        async with connect(f"ws://127.0.0.1:{port}/perception") as viewer:
            messages = [json.loads(await asyncio.wait_for(viewer.recv(), 5)) for _ in range(3)]
        assert all(m["type"] == "perception" for m in messages)
        assert messages[0]["usable"] is True
        assert messages[0]["age_ms"] == pytest.approx(20.0)
        assert feed.reads >= 3

    run_with(stream, body)


def test_no_perception_means_404_and_driving_still_works() -> None:
    async def body(port: int) -> None:
        with pytest.raises(InvalidStatus, match="404"):
            async with connect(f"ws://127.0.0.1:{port}/perception"):
                pass
        async with connect(f"ws://127.0.0.1:{port}/ws") as driver:
            await asyncio.wait_for(driver.recv(), 5)

    run_with(None, body)


def test_period_must_be_positive() -> None:
    with pytest.raises(ValueError, match="period_s"):
        PerceptionStream(FakePerceptionFeed(), period_s=0.0)


def test_page_draws_the_overlay_from_perception() -> None:
    page = load_page().decode()
    assert 'id="overlay"' in page
    assert "/perception" in page
    assert "drawOverlay" in page


class TestWiring:
    def test_disabled_perception_is_not_built(self) -> None:
        settings = JetankSettings.model_validate({"perception": {"enabled": False}})
        with contextlib.ExitStack() as stack:
            assert (
                perception_wiring.open_optional_perception(
                    settings, FakeFrameSource(), SystemClock(), stack
                )
                is None
            )

    def test_unloadable_model_means_no_perception(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def broken(_config: object) -> None:
            raise InferenceError("no TensorRT engine at models/x.engine")

        monkeypatch.setattr(perception_wiring, "build_frame_analyzer", broken)
        with contextlib.ExitStack() as stack:
            stream = perception_wiring.open_optional_perception(
                JetankSettings(), FakeFrameSource(), SystemClock(), stack
            )
        assert stream is None

    def test_fake_model_runs_and_stops_with_the_stack(self) -> None:
        frames = FakeFrameSource()
        with contextlib.ExitStack() as stack:
            stream = perception_wiring.open_optional_perception(
                JetankSettings(), frames, SystemClock(), stack
            )
            assert stream is not None
        assert not frames.closed  # the frame source belongs to the caller
