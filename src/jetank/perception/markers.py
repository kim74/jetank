"""
Finds the printed marker of the drop-off (ArUco, dictionary 4x4_50).

Layer: perception

The marker becomes a detection like any other, labelled ``drop_off``, so tracking, looking around
and facing work with it as they do with a toy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np

from jetank.domain.detection import BoundingBox, Detection
from jetank.domain.drop_off import DROP_OFF_LABEL
from jetank.errors import InferenceError

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from jetank.domain.models import Frame
    from jetank.domain.perception import FrameAnalysis
    from jetank.interfaces.analyzer import FrameAnalyzer


class MarkerFinder(Protocol):
    """Finds the drop-off's marker in a frame."""

    def find(self, frame: Frame) -> tuple[Detection, ...]: ...


class ArucoFinder:
    """:class:`MarkerFinder` with OpenCV, for the marker ``marker_id``."""

    def __init__(self, marker_id: int) -> None:
        self._id = marker_id
        aruco = cv2.aruco
        if hasattr(aruco, "ArucoDetector"):  # OpenCV 4.7 and later
            dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
            self._detect = aruco.ArucoDetector(dictionary).detectMarkers
        else:
            dictionary = aruco.Dictionary_get(aruco.DICT_4X4_50)
            self._detect = lambda grey: aruco.detectMarkers(grey, dictionary)

    def find(self, frame: Frame) -> tuple[Detection, ...]:
        """The marker, wherever it is in the frame.

        Raises:
            InferenceError: OpenCV failed.
        """
        try:
            corners, ids, _ = self._detect(cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY))
        except cv2.error as exc:
            raise InferenceError(f"looking for the marker failed: {exc}") from exc
        if ids is None:
            return ()
        size = (frame.image.shape[1], frame.image.shape[0])
        return tuple(
            _detection(np.clip(quad.reshape(4, 2) / size, 0.0, 1.0))
            for quad, found in zip(corners, ids.ravel(), strict=True)
            if found == self._id
        )


def _detection(corners: NDArray[np.float64]) -> Detection:
    (x1, y1), (x2, y2) = corners.min(axis=0), corners.max(axis=0)
    box = BoundingBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2))
    return Detection(label=DROP_OFF_LABEL, confidence=1.0, box=box)


class MarkerAnalyzer:
    """Adds the marker to what ``analyzer`` finds. Owns ``analyzer``."""

    def __init__(self, analyzer: FrameAnalyzer, finder: MarkerFinder) -> None:
        self._analyzer = analyzer
        self._finder = finder

    def analyze(self, frame: Frame) -> FrameAnalysis:
        analysis = self._analyzer.analyze(frame)
        found = self._finder.find(frame)
        return analysis.model_copy(update={"detections": (*analysis.detections, *found)})

    def close(self) -> None:
        self._analyzer.close()
