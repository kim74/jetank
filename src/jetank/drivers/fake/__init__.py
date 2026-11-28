"""In-memory implementations of every interface, for tests and simulation."""

from jetank.drivers.fake.camera import FakeCamera
from jetank.drivers.fake.clock import FakeClock
from jetank.drivers.fake.display import FakeDisplay
from jetank.drivers.fake.frame_source import FakeFrameSource
from jetank.drivers.fake.grasp_store import FakeGraspStore
from jetank.drivers.fake.host import FakeHostInfo
from jetank.drivers.fake.i2c import FakeI2CBus
from jetank.drivers.fake.inference import FakeFrameAnalyzer, FakeInferenceEngine
from jetank.drivers.fake.motors import FakeMotorDriver
from jetank.drivers.fake.perception_feed import FakePerceptionFeed
from jetank.drivers.fake.power import FakePowerMonitor
from jetank.drivers.fake.scene_store import FakeSceneStore
from jetank.drivers.fake.servo_bus import FakeServo, FakeServoBus

__all__ = [
    "FakeCamera",
    "FakeClock",
    "FakeDisplay",
    "FakeFrameAnalyzer",
    "FakeFrameSource",
    "FakeGraspStore",
    "FakeHostInfo",
    "FakeI2CBus",
    "FakeInferenceEngine",
    "FakeMotorDriver",
    "FakePerceptionFeed",
    "FakePowerMonitor",
    "FakeSceneStore",
    "FakeServo",
    "FakeServoBus",
]
