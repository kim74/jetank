"""
Perception results for the teleop page: JSON messages pushed over the ``/perception`` WebSocket.

Layer: app

Each viewer gets a :class:`~jetank.domain.perception_view.PerceptionView` every
``period_s``. Building one only copies the newest snapshot (the feed never blocks), so this
runs on the event loop without delaying the drive watchdog.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from websockets.exceptions import ConnectionClosed

from jetank.domain.perception_view import PerceptionView, RateMeter

if TYPE_CHECKING:
    from websockets.asyncio.server import ServerConnection

    from jetank.interfaces.perception_feed import PerceptionFeed

logger = logging.getLogger(__name__)


class PerceptionStream:
    """Sends the feed's newest snapshot to each ``/perception`` viewer, periodically.

    Args:
        feed: Where snapshots come from; never blocks.
        period_s: Seconds between two messages to one viewer.

    Raises:
        ValueError: ``period_s`` is not positive.
    """

    def __init__(self, feed: PerceptionFeed, period_s: float) -> None:
        if period_s <= 0:
            raise ValueError("period_s must be positive")
        self._feed = feed
        self._period_s = period_s

    async def serve_viewer(self, connection: ServerConnection) -> None:
        """Send messages to one viewer until it disconnects."""
        meter = RateMeter()
        try:
            while True:
                snapshot = self._feed.snapshot()
                fps = meter.update(snapshot.taken_s, snapshot.frames_analysed)
                await connection.send(PerceptionView.of(snapshot, fps).model_dump_json())
                await asyncio.sleep(self._period_s)
        except ConnectionClosed:
            pass
