"""Focused tests for TCP-frame delta teleoperation."""

from __future__ import annotations

import math

import pytest
from lerobot.processor import TransitionKey
from lerobot.processor.hil_processor import TELEOP_ACTION_KEY

from share.envs.manipulation_primitive.task_frame import ControlSpace, TaskFrame
from share.processor.action import TeleopToolFrameProcessorStep


class _FakeRobot:
    def __init__(self, tcp_rotvec):
        self._tcp_rotvec = tcp_rotvec

    def get_observation(self):
        pose = [0.4, 0.0, 0.2, *self._tcp_rotvec]
        return {f"{axis}.ee_pos": value for axis, value in zip(["x", "y", "z", "rx", "ry", "rz"], pose)}


def _run(tcp_rotvec, teleop_action, enable=True, space=ControlSpace.TASK):
    step = TeleopToolFrameProcessorStep(
        robots={"main": _FakeRobot(tcp_rotvec)},
        task_frame={"main": TaskFrame(space=space)},
        enable={"main": enable},
    )
    transition = {
        TransitionKey.COMPLEMENTARY_DATA: {TELEOP_ACTION_KEY: {"main": dict(teleop_action)}},
        TransitionKey.INFO: {},
    }
    return step(transition)[TransitionKey.COMPLEMENTARY_DATA][TELEOP_ACTION_KEY]["main"]


def _twist(x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, rz=0.0):
    return {"x.vel": x, "y.vel": y, "z.vel": z, "rx.vel": rx, "ry.vel": ry, "rz.vel": rz, "gripper.pos": 0.95}


def test_tool_pointing_down_maps_tool_z_to_task_minus_z():
    """With the usual flange-down orientation, pushing along tool +z moves down in the task frame."""
    out = _run([math.pi, 0.0, 0.0], _twist(z=0.1, rz=0.5))

    assert [out["x.vel"], out["y.vel"], out["z.vel"]] == pytest.approx([0.0, 0.0, -0.1])
    assert [out["rx.vel"], out["ry.vel"], out["rz.vel"]] == pytest.approx([0.0, 0.0, -0.5])
    assert out["gripper.pos"] == pytest.approx(0.95)


def test_tool_yawed_90deg_maps_tool_x_to_task_y():
    """Translation and rotation follow the tool axes, not the task axes."""
    out = _run([0.0, 0.0, math.pi / 2], _twist(x=0.1, rx=0.3))

    assert [out["x.vel"], out["y.vel"], out["z.vel"]] == pytest.approx([0.0, 0.1, 0.0], abs=1e-9)
    assert [out["rx.vel"], out["ry.vel"], out["rz.vel"]] == pytest.approx([0.0, 0.3, 0.0], abs=1e-9)


def test_disabled_or_joint_space_is_passthrough():
    """The step leaves teleop actions untouched unless TCP mode applies."""
    action = _twist(x=0.1, ry=0.2)

    assert _run([0.0, 0.0, math.pi / 2], action, enable=False) == action
    assert _run([0.0, 0.0, math.pi / 2], action, space=ControlSpace.JOINT) == action
