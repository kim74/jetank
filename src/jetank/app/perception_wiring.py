"""
Builds the perception pipeline for teleop: camera model, tracker, loop and worker thread.

Layer: app

Perception is optional like the camera: if it is disabled or the model cannot be loaded,
teleop runs without it (warning once) and the page shows no overlay.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from jetank.app.perception_stream import PerceptionStream
from jetank.app.perception_worker import PerceptionWorker
from jetank.app.wiring import build_frame_analyzer
from jetank.control.perception_loop import PerceptionLoop
from jetank.errors import HardwareError
from jetank.perception.tracker import IouTracker

if TYPE_CHECKING:
    import contextlib

    from jetank.config.settings import JetankSettings
    from jetank.interfaces.clock import Clock
    from jetank.interfaces.frame_source import FrameSource

logger = logging.getLogger(__name__)

#: Extra time :meth:`PerceptionWorker.close` grants a step beyond the frame timeout.
_ANALYSIS_ALLOWANCE_S = 0.5


def open_optional_perception(
    settings: JetankSettings,
    frames: FrameSource,
    clock: Clock,
    stack: contextlib.ExitStack,
) -> PerceptionStream | None:
    """Start the camera model on its own thread; ``None`` if disabled or unavailable.

    On exit the worker stops first (publishing ``stopped``), then the model is released. The
    frame source must be closed after this, which the caller's stack order ensures when it
    was registered earlier.

    Args:
        settings: ``perception``, ``detector``, ``tracker`` and ``camera.stall_timeout_s``.
        frames: The camera's newest-frame source.
        clock: Same time base as the frames.
        stack: Receives the close callbacks.
    """
    config = settings.perception
    if not config.enabled:
        logger.info("perception disabled (perception.enabled: false)")
        return None
    try:
        analyzer = build_frame_analyzer(settings.detector)
    except HardwareError as exc:
        logger.warning("camera model unavailable, teleop continues without perception: %s", exc)
        return None
    stack.callback(analyzer.close)
    if settings.detector.backend == "fake":
        logger.warning("perception uses the FAKE camera model: it never finds anything")
    timeout_s = settings.camera.stall_timeout_s
    loop = PerceptionLoop(
        frames, analyzer, IouTracker(settings.tracker), clock, config, frame_timeout_s=timeout_s
    )
    worker = PerceptionWorker(
        loop, config.max_fps, join_timeout_s=timeout_s + _ANALYSIS_ALLOWANCE_S
    )
    stack.callback(worker.close)
    worker.start()
    return PerceptionStream(loop, config.page_period_s)
