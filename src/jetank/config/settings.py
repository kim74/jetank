"""
Runtime configuration: every hardware address, bus, limit and calibration value lives here.

Layer: config

Values are resolved in this order (highest priority first):
1. Environment variables, prefixed ``JETANK_`` with ``__`` between nested keys,
   e.g. ``JETANK_MOTORS__I2C_BUS=1``.
2. The YAML file passed to :func:`load_settings`.
3. The defaults below.
"""

from __future__ import annotations

import difflib
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from jetank.config.approach import ApproachConfig
from jetank.config.base import SECTION as _SECTION
from jetank.config.base import Backend
from jetank.config.dataset import DatasetConfig
from jetank.config.deliver import DeliverConfig
from jetank.config.facing import FacingConfig
from jetank.config.grasp import GraspConfig
from jetank.config.look_around import LookAroundConfig
from jetank.config.perception import PerceptionConfig
from jetank.config.recording import RunsConfig, ScenesConfig, TeachConfig
from jetank.config.reposition import RepositionConfig
from jetank.config.servos import ArmConfig, GripperConfig, ServosConfig
from jetank.domain.coco import COCO_CLASSES
from jetank.domain.detection import Response
from jetank.errors import ConfigurationError

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from jetank.domain.models import TrackSpeeds

logger = logging.getLogger(__name__)

ENV_PREFIX: Final = "JETANK_"
ENV_NESTED_DELIMITER: Final = "__"
#: ``JETANK_*`` variables that are not settings (read directly by the hardware tests).
NON_SETTING_ENV_VARS: Final = frozenset(
    {"JETANK_ALLOW_MOTION", "JETANK_ALLOW_GROUND_DRIVE", "JETANK_CIRCLE_S"}
)


class MotorChannelConfig(BaseModel):
    """Wiring and calibration of one track motor on the PCA9685 + TB6612 board.

    The TB6612 takes a PWM input for speed and two digital inputs for direction; each is fed
    by its own PCA9685 channel.

    Attributes:
        pwm_channel: PCA9685 channel driving the H-bridge PWM (speed) input.
        forward_channel: PCA9685 channel driven high to run the track forward.
        reverse_channel: PCA9685 channel driven high to run the track in reverse.
        trim: Gain applied to this motor to compensate for mismatched motors.
        inverted: Flip the direction, for a motor wired the other way round.
    """

    model_config = _SECTION

    pwm_channel: int = Field(ge=0, le=15)
    forward_channel: int = Field(ge=0, le=15)
    reverse_channel: int = Field(ge=0, le=15)
    trim: float = Field(default=1.0, gt=0.0, le=1.5)
    inverted: bool = False

    @property
    def channels(self) -> frozenset[int]:
        """All PCA9685 channels this motor uses."""
        return frozenset((self.pwm_channel, self.forward_channel, self.reverse_channel))

    @model_validator(mode="after")
    def _distinct_channels(self) -> MotorChannelConfig:
        if len(self.channels) != 3:
            raise ValueError("pwm, forward and reverse must be three different channels")
        return self


class MotorsConfig(BaseModel):
    """Track motor driver (PCA9685 PWM expander feeding a TB6612 H-bridge).

    Channel defaults are the Adafruit MotorHAT layout, verified on the JETANK on 2026-10-16
    by pulsing each track with the tracks lifted.
    """

    model_config = _SECTION

    backend: Backend = "fake"
    # Orin Nano 40-pin header pins 3/5, verified with `i2cdetect -y -r 7`.
    i2c_bus: int = Field(default=7, ge=0)
    i2c_address: int = Field(default=0x60, ge=0x03, le=0x77)
    # 1526 Hz is the chip maximum (prescale 3); the legacy code asked for 1600 and got this.
    pwm_frequency_hz: int = Field(default=1526, ge=24, le=1526)
    left: MotorChannelConfig = MotorChannelConfig(
        pwm_channel=8, forward_channel=9, reverse_channel=10
    )
    right: MotorChannelConfig = MotorChannelConfig(
        pwm_channel=13, forward_channel=12, reverse_channel=11
    )

    @model_validator(mode="after")
    def _no_shared_channels(self) -> MotorsConfig:
        shared = self.left.channels & self.right.channels
        if shared:
            raise ValueError(f"left and right motors share PCA9685 channels: {sorted(shared)}")
        return self


class DriveConfig(BaseModel):
    """Safety limits for the drive controller.

    Attributes:
        max_speed: Fraction of full motor power that a full-scale command maps to.
        max_turn_speed: The same, for turning on the spot only (tracks equally fast in
            opposite directions); ``None`` = ``max_speed``. Turning on the spot does not
            move the robot toward anything, and on carpet it needs more force than
            ``max_speed`` 0.5 reliably gives (stalled at times, 2026-12-06). Anything with a
            forward or backward part, arcs included, stays under ``max_speed``.
        watchdog_timeout_s: Motors stop if no command arrives within this time.
    """

    model_config = _SECTION

    max_speed: float = Field(default=0.5, gt=0.0, le=1.0)
    max_turn_speed: float | None = Field(default=None, gt=0.0, le=1.0)
    watchdog_timeout_s: float = Field(default=0.5, gt=0.0, le=10.0)

    def limit_for(self, speeds: TrackSpeeds) -> float:
        """The power limit that applies to ``speeds``: the turn limit when spinning."""
        if speeds.is_spin and self.max_turn_speed is not None:
            return self.max_turn_speed
        return self.max_speed


class TeleopConfig(BaseModel):
    """Remote-control web server (``jetank teleop``).

    There is no authentication: anyone who can reach the port can drive the robot, so only
    run it on a trusted network.

    Attributes:
        host: Interface to listen on; ``0.0.0.0`` accepts connections from the network.
        port: TCP port for the control page and its WebSocket; 0 picks a free port.
        tick_period_s: How often the drive watchdog is checked. Must be well below
            ``drive.watchdog_timeout_s``.
        video_fps: Upper limit on live-video frames per second sent to the page.
        video_jpeg_quality: JPEG quality of the live video (higher = sharper, more data).
        idle_sleep_s: Seconds without an arm or gripper command after which the arm moves
            home and the servos go limp (also after the page has disconnected); 0 disables it.
    """

    model_config = _SECTION

    host: str = "0.0.0.0"  # reachable from the LAN on purpose
    port: int = Field(default=8080, ge=0, le=65535)
    tick_period_s: float = Field(default=0.05, gt=0.0, le=1.0)
    video_fps: float = Field(default=15.0, gt=0.0, le=30.0)
    video_jpeg_quality: int = Field(default=70, ge=10, le=95)
    idle_sleep_s: float = Field(default=120.0, ge=0.0)


class DisplayConfig(BaseModel):
    """SSD1306 OLED showing hostname, IP address, battery and mode.

    Attributes:
        i2c_bus / i2c_address: Where the display answers (``0x3C`` on ``/dev/i2c-7``).
        height: Panel height in pixels; the JETANK's panel is 128x32.
        refresh_period_s: How often the status is re-read; the panel is only rewritten
            when the text changes.
    """

    model_config = _SECTION

    backend: Backend = "fake"
    i2c_bus: int = Field(default=7, ge=0)
    i2c_address: int = Field(default=0x3C, ge=0x03, le=0x77)
    height: Literal[32, 64] = 32
    refresh_period_s: float = Field(default=2.0, ge=0.2, le=60.0)


class PowerConfig(BaseModel):
    """INA219 battery monitor (bus voltage only; it is not in the motor current path).

    Attributes:
        i2c_bus / i2c_address: Where the monitor answers (``0x41`` on ``/dev/i2c-7``).
        low_voltage_v: At or below this the display flags the battery as low. 10.5 V is
            3.5 V per cell for the JETANK's 3S pack.
    """

    model_config = _SECTION

    backend: Backend = "fake"
    i2c_bus: int = Field(default=7, ge=0)
    i2c_address: int = Field(default=0x41, ge=0x03, le=0x77)
    low_voltage_v: float = Field(default=10.5, gt=0.0, le=32.0)


class CameraConfig(BaseModel):
    """CSI camera (IMX219) captured through GStreamer ``nvarguscamerasrc``.

    Attributes:
        sensor_id: CSI port index (0 = CAM0).
        capture_width / capture_height / fps: Sensor mode requested from Argus.
        width / height: Size of the frames delivered to the application.
        flip_method: ``nvvidconv`` flip method (0 = none, 2 = rotate 180°).
        stall_timeout_s: No new frame for this long means the camera has stalled: readers
            stop waiting and treat the camera as faulty until frames arrive again.
    """

    model_config = _SECTION

    backend: Backend = "fake"
    sensor_id: int = Field(default=0, ge=0, le=7)
    capture_width: int = Field(default=1640, gt=0)
    capture_height: int = Field(default=1232, gt=0)
    fps: int = Field(default=30, gt=0, le=120)
    width: int = Field(default=640, gt=0)
    height: int = Field(default=480, gt=0)
    flip_method: int = Field(default=0, ge=0, le=7)
    stall_timeout_s: float = Field(default=1.0, gt=0.0, le=10.0)

    @model_validator(mode="after")
    def _output_not_larger_than_capture(self) -> CameraConfig:
        if self.width > self.capture_width or self.height > self.capture_height:
            raise ValueError("output size must not exceed capture size")
        return self


def _default_responses() -> dict[str, Response]:
    return {"cat": Response.CHASE, "dog": Response.CHASE, "person": Response.ALERT}


class DetectorConfig(BaseModel):
    """Object detector (YOLO exported to a TensorRT engine by ``scripts/export_detector.sh``).

    Attributes:
        backend: ``tensorrt`` runs the engine on the GPU; ``fake`` detects nothing.
        engine_path: Serialized TensorRT engine; relative paths are resolved from the
            working directory.
        class_names: Label for each output class index of the model, in order.
        confidence_threshold: Detections below this score are discarded.
        nms_iou_threshold: Overlapping boxes of the same class above this IoU are merged.
        mask_threshold: For a segmentation model, a mask cell above this (0..1) is part of
            the object.
        floor_label: The class of a segmentation model that marks the drivable floor; it is
            turned into the floor mask instead of detections. ``None``: no floor class.
        cut_floor: Cut floor out of each object's mask by its tint. Helps a model whose masks are
            coarse or boxes; takes pieces out of the good outlines of one trained on outlines
            (2027-01-02: aim off by up to 46 px with it, 12 px without).
        outlines: Also trace each object's outline, for drafting labels; not needed to drive.
        responses: What to do about each label; labels not listed are ignored.
    """

    model_config = _SECTION

    backend: Literal["tensorrt", "fake"] = "fake"
    engine_path: Path = Path("models/yolo11n_640_fp16.engine")
    class_names: tuple[str, ...] = COCO_CLASSES
    confidence_threshold: float = Field(default=0.4, gt=0.0, lt=1.0)
    nms_iou_threshold: float = Field(default=0.45, gt=0.0, lt=1.0)
    mask_threshold: float = Field(default=0.5, gt=0.0, lt=1.0)
    floor_label: str | None = None
    cut_floor: bool = True
    outlines: bool = False
    responses: dict[str, Response] = Field(default_factory=_default_responses)

    @model_validator(mode="after")
    def _labels_refer_to_known_classes(self) -> DetectorConfig:
        unknown = set(self.responses) - set(self.class_names)
        if unknown:
            raise ValueError(f"responses name labels the model does not know: {sorted(unknown)}")
        if self.floor_label is not None and self.floor_label not in self.class_names:
            raise ValueError(f"floor_label {self.floor_label!r} is not one of class_names")
        return self

    def response_for(self, label: str) -> Response:
        return self.responses.get(label, Response.IGNORE)


class TrackerConfig(BaseModel):
    """Frame-to-frame object tracker.

    Attributes:
        match_iou_threshold: Minimum overlap for a detection to continue an existing track.
        confirm_hits: Matches needed before a track counts as a real intruder (filters
            one-frame false positives).
        max_age_s: A track not matched for this long is dropped.
    """

    model_config = _SECTION

    match_iou_threshold: float = Field(default=0.3, gt=0.0, le=1.0)
    confirm_hits: int = Field(default=3, ge=1, le=100)
    max_age_s: float = Field(default=1.0, gt=0.0, le=60.0)


class EventsConfig(BaseModel):
    """Recording of confirmed intruders.

    Attributes:
        directory: Where annotated snapshots and JSON records are written.
        label_cooldown_s: After recording a label, further events of the same label are
            not recorded for this long (avoids floods when a track is lost and re-found).
    """

    model_config = _SECTION

    directory: Path = Path("events")
    label_cooldown_s: float = Field(default=30.0, ge=0.0)


class JetankSettings(BaseSettings):
    """Top-level configuration for the robot."""

    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_nested_delimiter=ENV_NESTED_DELIMITER,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    motors: MotorsConfig = MotorsConfig()
    drive: DriveConfig = DriveConfig()
    teleop: TeleopConfig = TeleopConfig()
    display: DisplayConfig = DisplayConfig()
    power: PowerConfig = PowerConfig()
    servos: ServosConfig = ServosConfig()
    gripper: GripperConfig = GripperConfig()
    arm: ArmConfig = ArmConfig()
    camera: CameraConfig = CameraConfig()
    detector: DetectorConfig = DetectorConfig()
    tracker: TrackerConfig = TrackerConfig()
    perception: PerceptionConfig = PerceptionConfig()
    facing: FacingConfig = FacingConfig()
    approach: ApproachConfig = ApproachConfig()
    grasp: GraspConfig = GraspConfig()
    look_around: LookAroundConfig = LookAroundConfig()
    deliver: DeliverConfig = DeliverConfig()
    reposition: RepositionConfig = RepositionConfig()
    events: EventsConfig = EventsConfig()
    teach: TeachConfig = TeachConfig()
    scenes: ScenesConfig = ScenesConfig()
    runs: RunsConfig = RunsConfig()
    dataset: DatasetConfig = DatasetConfig()

    @model_validator(mode="after")
    def _gripper_is_not_an_arm_joint(self) -> JetankSettings:
        if any(j.servo_id == self.gripper.servo_id for j in self.arm.joints.values()):
            raise ValueError("the gripper servo is also configured as an arm joint")
        return self

    @model_validator(mode="after")
    def _watchdog_checked_often_enough(self) -> JetankSettings:
        if self.teleop.tick_period_s >= self.drive.watchdog_timeout_s / 2:
            raise ValueError(
                "teleop.tick_period_s must be less than half of drive.watchdog_timeout_s, "
                "or the watchdog stops the tracks late"
            )
        return self

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Environment wins over init kwargs, which is where the YAML file contents arrive.
        return env_settings, init_settings


def load_settings(path: Path | None = None) -> JetankSettings:
    """Build settings from an optional YAML file plus ``JETANK_*`` environment variables.

    Args:
        path: YAML file to read; ``None`` uses defaults and environment only.

    Raises:
        ConfigurationError: The file is missing, is not a YAML mapping, or fails validation.
    """
    for name in unknown_environment_variables(os.environ):
        hint = difflib.get_close_matches(name.upper(), _setting_env_names(), n=1)
        logger.warning(
            "ignoring unknown environment variable %s%s",
            name,
            f" (did you mean {hint[0]}?)" if hint else "",
        )
    data = _read_yaml(path) if path is not None else {}
    try:
        return JetankSettings(**data)
    except ValidationError as exc:
        source = str(path) if path is not None else "defaults/environment"
        raise ConfigurationError(f"invalid configuration ({source}):\n{exc}") from exc


def unknown_environment_variables(environ: Mapping[str, str]) -> list[str]:
    """``JETANK_*`` variables in ``environ`` that do not name any setting.

    pydantic-settings silently ignores those, so a typo such as ``JETANK_MOTORS_BACKEND``
    (one underscore) would otherwise leave the default in place without any notice.
    """
    known = _setting_env_names() | NON_SETTING_ENV_VARS
    return sorted(
        name
        for name in environ
        if name.upper().startswith(ENV_PREFIX) and name.upper() not in known
    )


def _setting_env_names() -> frozenset[str]:
    return frozenset(_env_names(JetankSettings, ENV_PREFIX))


def _env_names(model: type[BaseModel], prefix: str) -> Iterator[str]:
    for field_name, field in model.model_fields.items():
        name = f"{prefix}{field_name}".upper()
        yield name
        annotation = field.annotation
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            yield from _env_names(annotation, name + ENV_NESTED_DELIMITER)


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigurationError(f"cannot read config file {path}: {exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"config file {path} is not valid YAML: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigurationError(f"config file {path} must contain a mapping at the top level")
    return data
