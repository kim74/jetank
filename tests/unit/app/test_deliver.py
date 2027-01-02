from __future__ import annotations

import pytest

from jetank.app import grasp_command
from jetank.app.cli import main
from jetank.app.deliver import deliver, describe
from jetank.app.grasp_command import for_delivery
from jetank.app.grasp_rig import GraspingRig
from jetank.config.settings import DriveConfig, JetankSettings
from jetank.control.arm import ArmController
from jetank.control.drive import DriveController
from jetank.control.drive_to_drop_off import DropOffOutcome, DropOffPhase, DropOffStatus
from jetank.control.gripper import GripperController
from jetank.domain.drop_off import DeliveryOutcome
from jetank.domain.servo import ServoState
from jetank.drivers.fake import FakeClock, FakeMotorDriver, FakeServo
from jetank.errors import ServoError
from tests.unit.control.drop_off_helpers import DropOffWorld
from tests.unit.control.test_grasp import GRIPPER, JOINTS, POSES, JawsBus

SETTINGS = for_delivery(
    JetankSettings.model_validate({"drive": {"max_speed": 1.0}, "facing": {"target_x": 0.5}})
)


class Delivery:
    def __init__(self, marker_deg: float = 0.0, temperature_c: int = 25) -> None:
        self.clock = FakeClock(100.0)
        self.motors = FakeMotorDriver()
        self.world = DropOffWorld(self.clock, self.motors, distance_cm=100.0, delay_s=0.2)
        self.world.heading_deg = -marker_deg
        self.world._tracks = self.world._capture()
        self.bus = JawsBus(
            servos={
                2: FakeServo(position=749),
                3: FakeServo(position=161),
                4: FakeServo(position=955),
            },
            jaws_stop_at=810,
        )
        self.hot = ServoState(
            servo_id=2,
            position=0,
            voltage_v=5.0,
            temperature_c=temperature_c,
            moving=False,
            torque_enabled=True,
        )
        self.rig = GraspingRig(
            perception=self.world,
            drive=DriveController(self.motors, self.clock, DriveConfig(max_speed=1.0)),
            arm=ArmController(self.bus, JOINTS, 150.0),
            gripper=GripperController(self.bus, GRIPPER, 0.8, 0.5, 0.35),
            jpeg=lambda: None,
            servos=lambda: (self.hot,),
        )
        self.rig.gripper.shut()
        self.lines: list[str] = []

    def run(self, holding: bool = True) -> DeliveryOutcome:
        return deliver(
            self.rig, SETTINGS, POSES, self.clock, self.clock.advance, self.lines.append, holding
        )

    @property
    def jaws(self) -> int:
        return self.bus.servos[4].position


@pytest.mark.parametrize("marker_deg", [0.0, 30.0, -75.0])
def test_the_toy_is_carried_to_the_marker_and_put_down(marker_deg: float) -> None:
    run = Delivery(marker_deg)
    assert run.run() is DeliveryOutcome.DELIVERED, run.lines
    assert run.jaws == GRIPPER.open_position
    assert run.lines[-1] == "delivered"
    assert run.world.toy_seen_from_robot()[1] > 45.0  # backed away
    assert run.motors.current.left == run.motors.current.right == 0.0


def test_without_a_marker_the_toy_is_put_down_where_the_robot_is() -> None:
    run = Delivery()
    run.world.visible = False
    run.world._tracks = ()
    assert run.run() is DeliveryOutcome.NOT_REACHED
    assert run.jaws == GRIPPER.open_position
    assert run.world.driven_cm < 1.0


def test_a_marker_that_vanishes_on_the_way_is_looked_for_again_then_given_up() -> None:
    run = Delivery()
    show = run.lines.append

    def watch(line: str) -> None:
        show(line)
        if line.startswith("driving"):
            run.world.visible = False

    outcome = deliver(run.rig, SETTINGS, POSES, run.clock, run.clock.advance, watch)
    assert outcome is DeliveryOutcome.NOT_REACHED
    assert any(line.startswith("drop-off lost") for line in run.lines)
    assert any(line.startswith("no drop-off in view") for line in run.lines)
    assert run.jaws == GRIPPER.open_position


def test_a_toy_lost_on_the_way_is_reported() -> None:
    run = Delivery()
    run.bus.servos[4].position = 655  # the jaws closed on nothing
    assert run.run() is DeliveryOutcome.TOY_LOST


def test_empty_jaws_may_try_the_way() -> None:
    run = Delivery()
    run.bus.servos[4].position = 655
    assert run.run(holding=False) is DeliveryOutcome.DELIVERED


def test_a_hot_servo_ends_the_carrying() -> None:
    run = Delivery(temperature_c=60)
    assert run.run() is DeliveryOutcome.NOT_REACHED
    assert any("too hot" in line for line in run.lines)
    assert run.world.driven_cm < 1.0


def test_a_servo_fault_while_putting_down_is_a_failure() -> None:
    run = Delivery()

    def watch(line: str) -> None:
        run.lines.append(line)
        if line == "lowering":
            run.bus.fail_with = ServoError("servo 2 reported fault 0x20")

    outcome = deliver(run.rig, SETTINGS, POSES, run.clock, run.clock.advance, watch)
    assert outcome is DeliveryOutcome.FAILED
    assert "0x20" in run.lines[-1]


def test_each_phase_is_described() -> None:
    assert describe(DropOffStatus(phase=DropOffPhase.DONE)) == "drop-off ?"
    done = DropOffStatus(phase=DropOffPhase.DONE, outcome=DropOffOutcome.REACHED, distance_cm=42.6)
    assert describe(done) == "drop-off reached (marker at 43 cm)"
    waiting = DropOffStatus(phase=DropOffPhase.WAITING)
    assert describe(waiting) == "waiting to see the marker again"


def test_for_delivery_keeps_the_toy_and_looks_for_the_marker() -> None:
    assert SETTINGS.deliver.enabled
    assert not SETTINGS.grasp.put_back


def test_the_deliver_command_is_wired(monkeypatch: pytest.MonkeyPatch) -> None:
    from jetank.app import cli

    monkeypatch.setattr(cli, "cmd_deliver", lambda settings: 7)
    monkeypatch.setattr(cli, "cmd_grasp", lambda settings, options: 8 if options.deliver else 9)
    assert main(["deliver"]) == 7
    assert main(["grasp", "--deliver"]) == 8
    assert main(["grasp"]) == 9
    assert grasp_command.GraspOptions("cow").deliver is False
