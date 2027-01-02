"""Protocols that controllers depend on; drivers implement them structurally."""

from jetank.interfaces.analyzer import FrameAnalyzer
from jetank.interfaces.camera import Camera
from jetank.interfaces.clock import Clock
from jetank.interfaces.detector import Detector
from jetank.interfaces.display import Display
from jetank.interfaces.events import EventSink
from jetank.interfaces.frame_source import FrameSource
from jetank.interfaces.grasp_memory import GraspMemory
from jetank.interfaces.grasp_store import GraspStore
from jetank.interfaces.host import HostInfo
from jetank.interfaces.i2c import I2CBus
from jetank.interfaces.inference import InferenceEngine
from jetank.interfaces.motors import MotorDriver
from jetank.interfaces.perception_feed import PerceptionFeed
from jetank.interfaces.power import PowerMonitor
from jetank.interfaces.run_store import RunStore
from jetank.interfaces.scene_store import SceneStore
from jetank.interfaces.servo import SerialPort, ServoBus
from jetank.interfaces.tracker import ObjectTracker

__all__ = [
    "Camera",
    "Clock",
    "Detector",
    "Display",
    "EventSink",
    "FrameAnalyzer",
    "FrameSource",
    "GraspMemory",
    "GraspStore",
    "HostInfo",
    "I2CBus",
    "InferenceEngine",
    "MotorDriver",
    "ObjectTracker",
    "PerceptionFeed",
    "PowerMonitor",
    "RunStore",
    "SceneStore",
    "SerialPort",
    "ServoBus",
]
