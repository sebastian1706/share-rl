"""Experiment MP-Net config for a UR5e peg-in-hole insertion (teleop first, RL later)."""

from __future__ import annotations

import logging
import random
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from lerobot.cameras.realsense import RealSenseCameraConfig
from lerobot.envs import EnvConfig
from lerobot.policies.sac.configuration_sac import SACConfig
from lerobot.utils.constants import ACTION, OBS_IMAGE, OBS_STATE
from pynput import keyboard

from share.envs.manipulation_primitive.config_manipulation_primitive import (
    EventConfig,
    GripperConfig,
    ImagePreprocessingConfig,
    ManipulationPrimitiveConfig,
    ManipulationPrimitiveProcessorConfig,
    MoveDeltaPrimitiveConfig,
    ObservationConfig,
    OpenLoopTrajectoryPrimitiveConfig,
    OpenLoopTrajectorySpec,
    PrimitiveEntryContext,
)
from share.envs.manipulation_primitive.env_manipulation_primitive import ManipulationPrimitive
from share.envs.manipulation_primitive.task_frame import (
    ControlMode,
    ControlSpace,
    PolicyMode,
    TaskFrame,
)
from share.envs.manipulation_primitive_net.config_manipulation_primitive_net import (
    ManipulationPrimitiveNetConfig,
)
from share.envs.manipulation_primitive_net.transitions import (
    AllOf,
    OnEvent,
    OnObservationThreshold,
    OnRobotSettled,
    OnSuccess,
    OnTargetPoseReached,
    OnTimeLimit,
    RewardClassifierTransition,
)
from share.robots.ur import URConfig
from share.utils.constants import DEFAULT_ROBOT_NAME
from share.teleoperators import TeleopEvents
from share.teleoperators.spacemouse import SpaceMouseConfig


# Keyboard flag that sends approach/insert/retract back to the teleop reset primitive.
ABORT_TO_RESET_EVENT = "abort_to_reset"
# Runtime value holding the start pose measured from the clamp pose (world xyz + extrinsic xyz Euler).
MEASURED_START_POSE_KEY = "measured_start_pose"


def _apply_runtime_origin(config: ManipulationPrimitiveConfig, env: ManipulationPrimitive, key: str | None) -> None:
    """Re-anchor the task frame at a runtime pose, if one was measured."""
    if key is None:
        return
    origin = env.get_runtime_value(key)
    if origin is None:
        raise RuntimeError(f"Runtime pose '{key}' missing; enter it through the measure primitive first.")
    for frame in config.task_frame.values():
        frame.origin = [float(v) for v in origin]


def _processor(
    fps: float,
    gripper: GripperConfig,
    foot_switch_event: int,
    teleop_frame: str = "task",
    ee_pos_axes: tuple[str, ...] = ("x", "y", "z", "rx", "ry", "rz"),
    crop_params_dict: dict[str, tuple[int, int, int, int]] | None = None,
) -> ManipulationPrimitiveProcessorConfig:
    return ManipulationPrimitiveProcessorConfig(
        fps=fps,
        # 128x128 matches the SAC encoder and the stock reward classifier input size.
        image_preprocessing=ImagePreprocessingConfig(crop_params_dict=crop_params_dict, resize_size=(128, 128)),
        observation=ObservationConfig(
            add_ee_velocity_to_observation=True,
            add_ee_wrench_to_observation=True,
            add_ee_pos_to_observation=True,
            ee_pos_axes=[f"{axis}.ee_pos" for axis in ee_pos_axes],
            add_joint_position_to_observation=False,
        ),
        gripper=gripper,
        teleop_frame=teleop_frame,
        events=EventConfig(
            key_mapping={
                TeleopEvents.RERECORD_EPISODE: keyboard.Key.left,
                TeleopEvents.STOP_RECORDING: keyboard.Key.down,
                ABORT_TO_RESET_EVENT: "r",
            },
            # One press fires once instead of for as long as the key is held.
            pulse_events=(ABORT_TO_RESET_EVENT,),
            foot_switch_mapping={
                (TeleopEvents.SUCCESS,): {"device": foot_switch_event, "toggle": False},
            },
        ),
    )


def _insert_sac_policy(
    pose_min: list[float],
    pose_max: list[float],
    wrench_limits: list[float],
    max_speed_m_s: float,
    max_lateral_speed_m_s: float | None,
    device: str,
    online_steps: int,
    online_buffer_capacity: int,
    offline_buffer_capacity: int,
) -> SACConfig:
    """SAC for the insert primitive; normalization ranges come from its bounds and limits.

    Insert state = TCP pose channels (``pose_min``/``pose_max``), TCP twist (6), wrench (6);
    action = xyz TCP velocity in the insert task frame (3), the channels the SpaceMouse records.
    Its range is +-max_lateral_speed_m_s for x/y and +-max_speed_m_s for z.
    """
    lateral = max_speed_m_s if max_lateral_speed_m_s is None else max_lateral_speed_m_s
    action_limit = [lateral, lateral, max_speed_m_s]
    twist_limit = [max_speed_m_s] * 3 + [0.2] * 3
    # Contact forces can exceed the soft wrench limits briefly.
    wrench_limit = [2.0 * v for v in wrench_limits]
    return SACConfig(
        device=device,
        storage_device="cpu",
        online_steps=online_steps,
        online_buffer_capacity=online_buffer_capacity,
        offline_buffer_capacity=offline_buffer_capacity,
        use_torch_compile=False,
        # Frozen pretrained ResNet-10 (as in HIL-SERL); the default encoder would stay frozen at
        # its random initialization.
        vision_encoder_name="helper2424/resnet10",
        freeze_vision_encoder=True,
        # Low initial entropy weight: the default 1.0 makes early rollouts mostly random jitter.
        temperature_init=1e-2,
        # HIL-SERL value for 10 Hz control (fps). At 30 Hz use ~0.997 for the same horizon.
        discount=0.99,
        dataset_stats={
            OBS_IMAGE: {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
            OBS_STATE: {
                "min": pose_min + [-v for v in twist_limit] + [-v for v in wrench_limit],
                "max": pose_max + twist_limit + wrench_limit,
            },
            ACTION: {"min": [-v for v in action_limit], "max": action_limit},
        },
    )


def _compliant_overrides(wrench_limits: list[float]) -> dict:
    # The UR controller falls back to stiff moveL (which ignores RELATIVE velocity targets)
    # and drops the URConfig compliance settings whenever a primitive omits them.
    return {
        "use_force_mode": True,
        "wrench_limits": list(wrench_limits),
        "compliance_reference_limit_enable": [True] * 6,
    }


@ManipulationPrimitiveConfig.register_subclass("randomized_open_loop_target")
@dataclass
class RandomizedOpenLoopTargetPrimitiveConfig(OpenLoopTrajectoryPrimitiveConfig):
    """Open-loop trajectory whose goal gets a fresh uniform task-frame offset on every entry."""

    # Half-width of the uniform offset per axis, in task-frame units (m / rad).
    target_noise: list[float] = field(default_factory=lambda: [0.0] * 6)
    # Runtime pose that replaces the task-frame origin on entry (None keeps the configured origin).
    origin_runtime_key: str | None = None

    def on_entry(self, env: ManipulationPrimitive, entry_context: PrimitiveEntryContext | None) -> None:
        _apply_runtime_origin(self, env, self.origin_runtime_key)
        super().on_entry(env, entry_context)

    def resolve_trajectory(self, entry_context):
        start_pose, goal_pose = super().resolve_trajectory(entry_context)
        for name, pose in goal_pose.items():
            goal_pose[name] = [
                float(value + random.uniform(-noise, noise))
                for value, noise in zip(pose, self.target_noise)
            ]
        return start_pose, goal_pose


@ManipulationPrimitiveConfig.register_subclass("runtime_origin_move_delta")
@dataclass
class RuntimeOriginMoveDeltaPrimitiveConfig(MoveDeltaPrimitiveConfig):
    """move_delta whose task-frame origin is replaced by a runtime pose on entry."""

    origin_runtime_key: str | None = None

    def on_entry(self, env: ManipulationPrimitive, entry_context: PrimitiveEntryContext | None) -> None:
        _apply_runtime_origin(self, env, self.origin_runtime_key)
        super().on_entry(env, entry_context)


@ManipulationPrimitiveConfig.register_subclass("measure_clamp_start")
@dataclass
class MeasureClampStartPrimitiveConfig(ManipulationPrimitiveConfig):
    """Holds the arm, measures the clamp (object_perception_ros) and stores the start pose.

    Entry blocks for ~6 s (tracking reset + pose averaging) while the controller holds the
    pose. On success ``primitive_complete`` is set and the start pose is written to
    ``MEASURED_START_POSE_KEY``; on failure it stays unset (the graph returns to reset).
    """

    calibration_path: str = ""
    robot_ip: str = "192.168.12.240"
    hand_eye_path: str | None = None
    # share-rl cameras that are the perception camera too (the D405 as policy camera): they are
    # closed while the perception container's camera service runs, then reopened.
    handover_camera_names: list[str] = field(default_factory=list)
    # Largest accepted rotation between measured and calibrated clamp after resolving the
    # 180 deg symmetry about the clamp z axis; the clamp only slides along the rail.
    max_rotation_deg: float = 15.0

    def make(self, robot_dict, teleop_dict, cameras, device: str = "cpu"):
        env, env_processor, action_processor = super().make(robot_dict, teleop_dict, cameras, device)
        env.uses_autonomous_step = True
        return env, env_processor, action_processor

    def on_entry(self, env: ManipulationPrimitive, entry_context: PrimitiveEntryContext | None) -> None:
        from experiments.envs import clamp_pose

        start_pose, _target_pose = self.resolve_targets(entry_context)
        env.set_target_pose(start_pose, info_key=self.target_pose_info_key)
        env.apply_task_frames()
        calibration = clamp_pose.load_calibration(self.calibration_path)
        handover = [env.cameras[name] for name in self.handover_camera_names]
        try:
            for camera in handover:
                camera.disconnect()
            if handover:
                clamp_pose.start_camera_service(clamp_pose.PERCEPTION_DIR)
            base_object = clamp_pose.measure_object_in_base(self.robot_ip, self.hand_eye_path)
        except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as error:
            logging.error("Clamp pose measurement failed: %s", error)
            return
        finally:
            if handover:
                try:
                    clamp_pose.stop_camera_service(clamp_pose.PERCEPTION_DIR)
                finally:
                    for camera in handover:
                        camera.connect()
        base_object, flipped, rotation_deg = clamp_pose.resolve_z_flip(
            base_object, clamp_pose.calibrated_object_pose(calibration)
        )
        if flipped:
            logging.info("Clamp pose was turned 180 deg about its z axis (symmetric mesh); flipped back.")
        if rotation_deg > self.max_rotation_deg:
            logging.error("Measured clamp rotated %.1f deg from the calibrated one; rejected.", rotation_deg)
            return
        measured = clamp_pose.start_pose_from_object(base_object, calibration["start_in_object"])
        # The clamp may sit anywhere on the rail, so the distance to the calibrated start is only logged.
        shift = float(np.linalg.norm(np.subtract(measured[:3], calibration["start_pose"][:3])))
        logging.info("Measured start pose %s (%.1f mm from calibration)", [round(v, 4) for v in measured], 1e3 * shift)
        env.set_runtime_value(MEASURED_START_POSE_KEY, measured)
        env._primitive_complete = True


@EnvConfig.register_subclass("ur5e_peg_insertion")
@dataclass
class UR5ePegInsertionEnvConfig(ManipulationPrimitiveNetConfig):
    """Teleop near the (possibly tilted) hole, move to a start pose, insert, pull out.

    Graph with a start pose (mode B ``start_pose`` or mode A measured ``insert_origin``):
        reset --success--> approach --complete--> insert --success/time limit--> retract
        (with lever_angle_deg != 0: insert --success--> lever --complete--> retract)
        retract --complete--> approach   (episodes repeat without the operator)
        approach/insert/retract --key "r"--> reset   (recover, e.g. regrasp the peg)
    Without one, ``approach`` is skipped, insert keeps the entry orientation and retract
    returns to reset. Success in insert: foot switch, plus depth (mode A) or the reward
    classifier (``success_classifier_path``) combined with a minimum depth (mode B).

    ``insert_origin`` is the TCP pose (world xyz + extrinsic xyz Euler) with the peg fully
    seated, so the insert task frame is aligned with the hole and its +z points into the
    hole (UR tool z). Measure it with ``share-design-constraints``.
    """

    # Control/policy rate. 10 Hz as in HIL-SERL: at 30 Hz the sparse success reward had to
    # propagate over 3x more steps and the learner (~6 updates/s on a laptop) fell further behind.
    # peg_insertion_c demos were recorded at 30 Hz; the learner subsamples them (stride 3).
    fps: int = 10
    start_primitive: str = "reset"
    reset_primitive: str = "reset"

    robot_ip: str = "192.168.12.240"
    # SCHED_RR for the 500 Hz control loop; needs an rtprio limit for the user (see `ulimit -r`).
    soft_real_time: bool = True
    # SpaceMouse axes in reset/insert: "tcp" follows the tool axes, "task" the task-frame axes.
    teleop_frame: str = "tcp"
    # SpaceMouse rotation axes that stay active (in teleop_frame); the others are ignored,
    # e.g. ["rz"] turns only about the tool shaft. Translation is unaffected.
    teleop_rotation_axes: list[str] = field(default_factory=lambda: ["rx", "ry", "rz"])
    # RealSense D455 (replaced the D435 261922074611), recorded as observation.images.main.
    camera_serial_number: str = "234322306177"
    # Optional second camera, recorded as observation.images.d405 (--env.use_second_camera=true).
    # Datasets recorded with it need it on as well; off matches D455-only datasets.
    use_second_camera: bool = False
    # Crop (top, left, height, width) of the D455 frame (1280x720) applied before the 128x128 resize,
    # so the screwdriver tip and DIN-rail latch fill the image. Tied to the camera position set
    # 2026-12-02; re-check it whenever the camera moves. None keeps the full frame.
    main_camera_crop: list[int] | None = field(default_factory=lambda: [330, 580, 240, 240])
    second_camera_serial_number: str = "260322272294"
    # Camera the policy (and the reward classifier) sees. "d455": the fixed D455 above, recorded as
    # observation.images.main. "d405": the D405 wrist camera (new mount 2026-12), recorded as
    # observation.images.wrist; it moves with the tool, so the image is relative to the peg and the
    # clamp position on the rail does not matter. D455 datasets, classifiers and checkpoints do
    # not fit a d405 run (other image key): record new demos and train a new classifier.
    # With clamp_start_calibration the D405 is handed to the perception container during measure.
    policy_camera: str = "d455"
    # Crop (top, left, height, width) of the D405 frame (848x480) before the 128x128 resize: tight
    # around the screwdriver tip (~(437, 120); fixed in the image, it moves with the camera) and the
    # clamp face beside it. Tied to the wrist mount of 2026-12-18; re-check it whenever the mount
    # changes. None keeps the full frame (squeezed to a square).
    wrist_camera_crop: list[int] | None = field(default_factory=lambda: [20, 345, 200, 200])
    # D405 color rate at 848x480. 30 needs USB 3; over USB 2 only 10 (or 5) works at this resolution.
    # At 10 the control loop (fps=10) waits for each new frame, so steps follow the camera clock.
    # The image itself is the same, so demos and classifiers recorded at 30 still fit.
    wrist_camera_fps: int = 30
    # /dev/input/event<N> of the foot switch. None resolves it from foot_switch_by_id, since the
    # event number changes across reboots and replugging.
    foot_switch_event: int | None = None
    foot_switch_by_id: str = "/dev/input/by-id/usb-PCsensor_FootSwitch-event-kbd"

    # Mode A (True): insert works in a measured hole frame (insert_origin), with a scripted
    # approach along the hole axis and depth-based success.
    # Mode B (False, HIL-SERL style): insert works in world coordinates inside workspace bounds,
    # episodes start from a fixed start pose, and success comes from the foot switch and an
    # optional reward classifier. No hole origin is needed.
    use_hole_frame: bool = False

    # Mode B: the per-episode start pose (world xyz + extrinsic xyz Euler), read off the live
    # pose line of share-design-constraints in reset. approach and insert are anchored at it;
    # insert is bounded to +-workspace_half_size_m along the start pose's tool axes and holds
    # its orientation. Without a start pose every episode starts in reset, unbounded.
    # Read 2026-12-02 after repositioning (peg ~1-2 cm in front of the hole, ~10 deg tilt).
    # Previous: [-0.4506, 0.0063, 0.1044, -3.1271, -0.1512, 3.1024].
    start_pose: list[float] | None = field(
        default_factory=lambda: [-0.4396, 0.1897, 0.1094, -3.1101, -0.1749, 3.1291]
    )
    workspace_half_size_m: float = 0.03
    # Mode B with a clamp-relative start pose: calibration from `python -m experiments.envs.clamp_pose`
    # (scan pose + start pose in the clamp frame). Then reset --success--> scan (move to the scan
    # pose) --> measure (FoundationPose on the D405 via object_perception_ros, ~6 s) --> approach,
    # and approach/insert are anchored at the measured start pose instead of start_pose.
    # Needs the perception container running on the D405 (so use_second_camera=False).
    clamp_start_calibration: str | None = None
    # Measure the clamp again after every retract (otherwise only after the reset primitive).
    rescan_every_episode: bool = False
    scan_move_duration_s: float = 4.0
    # hand_eye.json for the D405 (None: newest in ~/Projects/lerobot_ur/outputs/hand_eye).
    clamp_hand_eye_path: str | None = None
    # Uniform offset of the start pose per episode, lateral to the tool axis. Large enough that
    # the policy has to find the slot in the wrist image (see policy_pose_axes).
    start_xy_noise_m: float = 0.006
    # TCP pose channels in the insert policy state (twist and wrench are always in). Default none:
    # the state is twist (6) + wrench (6), so the policy works from the wrist image and contact
    # force only. With x/y/rotation it learned "go to the seated xy" from the numbers and ignored
    # the image; z (depth from the start pose) shifts with the start pose, measurement error,
    # clamp play and rail torsion, so the seated depth varied between 1 and 15 mm.
    # Older layouts: ["z"] = 13-dim state (2026-12-18 to 2026-12-21, convert by dropping index 0),
    # ["x", "y", "z", "rx", "ry", "rz"] = 18-dim state (before 2026-12-18, keep indices 6-17).
    policy_pose_axes: list[str] = field(default_factory=list)
    start_move_duration_s: float = 4.0
    # Insert starts only once the timed approach is done AND the TCP has settled below these
    # speeds (or after the timeout). The compliant arm lags long moves: after the scan pose
    # insert started at 40-60 mm/s and 0.35 rad/s (training starts: 4-10 mm/s, <0.05 rad/s),
    # with a blurred image, and the first episode after every measurement failed (2026-12-22).
    approach_settle_max_linear_speed_m_s: float = 0.01
    approach_settle_max_angular_speed_rad_s: float = 0.05
    approach_settle_timeout_s: float = 3.0
    # Reward classifier checkpoint (train_reward_classifier.py) used as success detector in insert.
    # Use an image-only classifier: one trained with --use-state learns the seated xy position and
    # goes blind when the clamp shifts. Validated (D405, gw92_3 with end stop, 2026-12-21):
    # outputs/reward_classifier/gw92_3_wrist_z3/checkpoints/003000 at threshold 0.8.
    success_classifier_path: str | None = None
    success_classifier_threshold: float = 0.7
    # Force gate combined with the classifier: success also needs the TCP force along the tool z
    # at or below this value (N, negative = pushing into the slot). The classifier alone fires
    # once the peg is in the slot but not yet seated; seated, the tip pushes against the slot
    # bottom at the insert force limit. Unlike a depth gate it does not depend on where the clamp
    # sits, so play and rail torsion do not shift it. Measured 2026-12-21 (gw92_3, D405): seated
    # -13 to -18 N, free in the slot or beside the latch about 0 N. None disables the gate.
    success_max_force_z_n: float | None = -10.0

    # Mode A. Stale: measured with the previous clamp, re-measure before use_hole_frame=True.
    # Measured 2026-11-02 15:50 with share-design-constraints after the clamp moved
    # (peg seated, TCP z into the hole, ~42 deg tilt). Previous: 2026-10-26, ~29 deg tilt.
    insert_origin: list[float] = field(
        default_factory=lambda: [-0.379031, -0.097454, 0.193795, -3.064364, -0.726180, 3.080755]
    )
    # Pre-insert pose: this far back along the hole axis (task -z) from the seated pose.
    pre_insert_offset_m: float = 0.02
    # Uniform lateral offset (hole-frame x/y) of the pre-insert pose, so episodes do not all start alike.
    pre_insert_xy_noise_m: float = 0.003
    approach_duration_s: float = 4.0
    # Bounds in the hole frame (+z into the hole): a little lateral play, from just behind
    # the pre-insert pose down to slightly past seated.
    insert_min_pose: list[float] = field(default_factory=lambda: [-0.01, -0.01, -0.03, -0.2, -0.2, -0.2])
    insert_max_pose: list[float] = field(default_factory=lambda: [0.01, 0.01, 0.005, 0.2, 0.2, 0.2])
    insert_max_duration_s: float = 15.0
    # Auto success once the TCP is within this distance of the seated pose along the hole
    # axis (hole-frame z = 0). The foot switch still works as a manual override.
    seated_depth_tolerance_m: float = 0.002
    # Pulled straight back along the tool axis, so it also works for a tilted hole.
    retract_distance_m: float = 0.05
    retract_duration_s: float = 1.5
    # After a detected success, rotate the peg about the tool tip (the TCP) by this angle before
    # retracting, e.g. to lever the latch. 0 disables the lever primitive. The axis is a tool axis:
    # "ry" tilts the handle across the DIN rail, "rx" along it, "rz" twists about the shaft.
    # A positive "ry" swings the handle towards tool -x; use a negative angle for the other side.
    lever_angle_deg: float = 0.0
    lever_axis: str = "ry"
    lever_duration_s: float = 2.0
    closed_gripper_position: float = 1.0
    # The tool (screwdriver) stays in the gripper, so the gripper is held closed everywhere.
    # True lets the SpaceMouse buttons open/close it in reset, e.g. to regrasp.
    gripper_control_in_reset: bool = False

    teleop_wrench_limits: list[float] = field(default_factory=lambda: [25.0, 25.0, 25.0, 5.0, 5.0, 5.0])
    insert_wrench_limits: list[float] = field(default_factory=lambda: [10.0, 10.0, 15.0, 1.0, 1.0, 1.0])

    # SAC for insert. Its action range caps the policy's xyz speed. SAC's exploration noise scales
    # with this range: at 0.05 m/s it was ~0.02 m/s, 5x the demo actions (99% below 0.018 m/s in
    # peg_insertion_c), so rollouts drifted randomly. "cuda" falls back to "cpu" without a GPU.
    policy_max_speed_m_s: float = 0.02
    # Lower cap for the lateral (x/y) policy speed; None uses policy_max_speed_m_s. The demos
    # correct sideways slowly, so a smaller range keeps early random lateral moves from losing
    # the slot and makes the demo corrections a larger share of the range. Only the policy
    # output is capped; SpaceMouse interventions keep their full speed.
    policy_max_lateral_speed_m_s: float | None = 0.01
    policy_device: str = "cuda"
    policy_online_steps: int = 100_000
    # Replay buffers keep 128x128 images as float32 (~0.2 MB per online and ~0.4 MB per offline
    # transition and camera), so LeRobot's 100k defaults would need tens of GB. None picks
    # online/offline sizes for ~4 GB of RAM: 5000/8000 with one camera, 2500/4000 with two. The
    # offline buffer must hold every demo frame (30 demos are ~7400) plus later SpaceMouse corrections.
    policy_online_buffer_capacity: int | None = None
    policy_offline_buffer_capacity: int | None = None

    def __post_init__(self):
        if self.foot_switch_event is None:
            event_path = Path(self.foot_switch_by_id).resolve()
            if not event_path.name.startswith("event"):
                raise FileNotFoundError(f"Foot switch not found at {self.foot_switch_by_id}; is it plugged in?")
            self.foot_switch_event = int(event_path.name.removeprefix("event"))
        measure_clamp = self.clamp_start_calibration is not None
        clamp_calibration = None
        if measure_clamp:
            from experiments.envs import clamp_pose

            if self.use_hole_frame:
                raise ValueError("clamp_start_calibration needs use_hole_frame=False (mode B).")
            if self.use_second_camera:
                raise ValueError("clamp_start_calibration: use policy_camera='d405' instead of use_second_camera.")
            clamp_calibration = clamp_pose.load_calibration(self.clamp_start_calibration)

        if self.policy_camera not in ("d455", "d405"):
            raise ValueError(f"policy_camera must be 'd455' or 'd405', got {self.policy_camera!r}")
        wrist_policy_camera = self.policy_camera == "d405"
        if wrist_policy_camera and self.use_second_camera:
            raise ValueError("policy_camera='d405' already uses the D405; drop use_second_camera.")
        if wrist_policy_camera:
            crop = {"wrist": tuple(self.wrist_camera_crop)} if self.wrist_camera_crop else None
        else:
            crop = {"main": tuple(self.main_camera_crop)} if self.main_camera_crop else None
        free_gripper = GripperConfig(enable=True, discretize=True)
        # Keep the peg clamped while inserting and retracting.
        holding_gripper = GripperConfig(enable=False, static_pos=self.closed_gripper_position)
        reset_gripper = free_gripper if self.gripper_control_in_reset else holding_gripper

        self.robot = URConfig(
            robot_ip=self.robot_ip,
            frequency=500,
            soft_real_time=self.soft_real_time,
            rt_core=3,
            use_gripper=True,
            wrench_limits=list(self.teleop_wrench_limits),
            compliance_reference_limit_enable=[True] * 6,
        )
        translation_speed_m_s = 0.1
        action_scale = [translation_speed_m_s] * 3 + [0.5, 0.5, 0.5]
        if self.teleop_frame == "tcp":
            # SpaceMouse z points up out of the cap, UR tool z points out of the tool. Rotate the
            # SpaceMouse frame 180 deg about x (flip y, z and their rotations) so pushing the cap
            # down moves along tool +z while staying right-handed.
            action_scale = [s * sign for s, sign in zip(action_scale, [1, -1, -1, 1, -1, -1])]
        unknown_axes = set(self.teleop_rotation_axes) - {"rx", "ry", "rz"}
        if unknown_axes:
            raise ValueError(f"teleop_rotation_axes accepts rx, ry, rz; got {sorted(unknown_axes)}")
        for index, axis in enumerate(("rx", "ry", "rz"), start=3):
            if axis not in self.teleop_rotation_axes:
                action_scale[index] = 0.0
        # Start closed so a held peg is not dropped when the script starts.
        self.teleop = SpaceMouseConfig(
            action_scale=action_scale,
            initial_gripper_pos=self.closed_gripper_position,
            # Touching the SpaceMouse takes over from the insert policy (human-in-the-loop RL).
            include_intervention_event=True,
        )
        if wrist_policy_camera:
            # Same color profile as the perception container's D405 service.
            self.cameras = {
                "wrist": RealSenseCameraConfig(
                    serial_number_or_name=self.second_camera_serial_number,
                    fps=self.wrist_camera_fps,
                    width=848,
                    height=480,
                ),
            }
        else:
            self.cameras = {
                "main": RealSenseCameraConfig(serial_number_or_name=self.camera_serial_number),
            }
        if self.use_second_camera:
            self.cameras["d405"] = RealSenseCameraConfig(serial_number_or_name=self.second_camera_serial_number)
        two_cameras = len(self.cameras) > 1
        online_capacity = self.policy_online_buffer_capacity or (2_500 if two_cameras else 5_000)
        offline_capacity = self.policy_offline_buffer_capacity or (4_000 if two_cameras else 8_000)

        reset_primitive = ManipulationPrimitiveConfig(
            task_frame=TaskFrame(
                target=[0.0] * 6,
                space=ControlSpace.TASK,
                control_mode=[ControlMode.POS] * 6,
                policy_mode=[PolicyMode.RELATIVE] * 6,
                controller_overrides=_compliant_overrides(self.teleop_wrench_limits),
                origin=[0.0] * 6,
            ),
            processor=_processor(self.fps, reset_gripper, self.foot_switch_event, self.teleop_frame, crop_params_dict=crop),
            notes="Free 6-DoF teleop: grasp the peg and bring it near the hole, then press success.",
        )

        policy_device = self.policy_device if torch.cuda.is_available() else "cpu"
        policy_kwargs = dict(
            wrench_limits=self.insert_wrench_limits,
            max_speed_m_s=self.policy_max_speed_m_s,
            max_lateral_speed_m_s=self.policy_max_lateral_speed_m_s,
            device=policy_device,
            online_steps=self.policy_online_steps,
            online_buffer_capacity=online_capacity,
            offline_buffer_capacity=offline_capacity,
        )

        if self.use_hole_frame:
            origin_measured = any(abs(v) > 0.0 for v in self.insert_origin)
            insert_origin = list(self.insert_origin)
            insert_min_pose = list(self.insert_min_pose) if origin_measured else None
            insert_max_pose = list(self.insert_max_pose) if origin_measured else None
            pose_axes = ("x", "y", "z", "rx", "ry", "rz")
            margin_m = 0.005
            pose_min = [v - margin_m for v in self.insert_min_pose[:3]] + [-0.1] * 3
            pose_max = [v + margin_m for v in self.insert_max_pose[:3]] + [0.1] * 3
            # Smooth timed move onto the hole axis with the hole orientation, starting from
            # wherever reset or retract ended (press success only once the peg is close to the hole).
            start_origin = insert_origin
            start_target = [0.0, 0.0, -float(self.pre_insert_offset_m), 0.0, 0.0, 0.0]
            start_noise = [float(self.pre_insert_xy_noise_m)] * 2 + [0.0] * 4
            start_duration_s = float(self.approach_duration_s)
            has_start_move = origin_measured
            hold_start_orientation = False
        else:
            origin_measured = False
            if self.start_pose is not None or measure_clamp:
                # Anchor insert (and approach) at the start pose, like the hole frame in mode A:
                # pose, actions and bounds are relative to it along the tool axes, orientation
                # stays near zero (no +-pi wrap), and the first insert observation is expressed in
                # the same frame as approach's last one.
                # With measure_clamp the origin is replaced on entry by the measured start pose.
                insert_origin = list(clamp_calibration["start_pose"] if measure_clamp else self.start_pose)
                half = float(self.workspace_half_size_m)
                insert_min_pose = [-half] * 3 + [-0.2] * 3
                insert_max_pose = [half] * 3 + [0.2] * 3
                pose_axes = ("x", "y", "z", "rx", "ry", "rz")
                margin_m = 0.01
                pose_min = [-half - margin_m] * 3 + [-0.1] * 3
                pose_max = [half + margin_m] * 3 + [0.1] * 3
                hold_start_orientation = True
            else:
                logging.warning(
                    "ur5e_peg_insertion mode B without start_pose: insert runs in world coordinates, "
                    "unbounded, with a 1 m placeholder pose range. Set --env.start_pose."
                )
                insert_origin = [0.0] * 6
                insert_min_pose = insert_max_pose = None
                # World orientation sits near the rotvec wrap at +-pi; keep only xyz in the state.
                pose_axes = ("x", "y", "z")
                pose_min, pose_max = [-1.0] * 3, [1.0] * 3
                hold_start_orientation = False
            start_origin = insert_origin
            start_target = [0.0] * 6
            start_noise = [float(self.start_xy_noise_m)] * 2 + [0.0] * 4
            start_duration_s = float(self.start_move_duration_s)
            has_start_move = self.start_pose is not None or measure_clamp

        # Keep only the requested pose channels in the policy state, with their bounds.
        pose_bounds = dict(zip(pose_axes, zip(pose_min, pose_max)))
        unknown_pose_axes = set(self.policy_pose_axes) - set(pose_bounds)
        if unknown_pose_axes:
            raise ValueError(f"policy_pose_axes must be a subset of {list(pose_axes)}; got {sorted(unknown_pose_axes)}")
        pose_axes = tuple(axis for axis in pose_axes if axis in self.policy_pose_axes)
        pose_min = [pose_bounds[axis][0] for axis in pose_axes]
        pose_max = [pose_bounds[axis][1] for axis in pose_axes]

        # Timed move to the per-episode start pose (randomized), from wherever reset or
        # retract ended. Press success in reset only once the peg is close to that pose.
        approach_primitive = RandomizedOpenLoopTargetPrimitiveConfig(
            task_frame=TaskFrame(
                target=[0.0] * 6,
                space=ControlSpace.TASK,
                control_mode=[ControlMode.POS] * 6,
                policy_mode=[None] * 6,
                controller_overrides=_compliant_overrides(self.teleop_wrench_limits),
                origin=start_origin,
            ),
            trajectory=OpenLoopTrajectorySpec(
                target=start_target,
                frame="task",
                duration_s=start_duration_s,
            ),
            target_noise=start_noise,
            origin_runtime_key=MEASURED_START_POSE_KEY if measure_clamp else None,
            processor=_processor(self.fps, holding_gripper, self.foot_switch_event, crop_params_dict=crop),
            notes="Scripted move to a randomized start pose in front of the hole.",
        )

        # move_delta with a zero delta resolves non-absolute fixed axes to the entry pose;
        # a plain primitive would drive them to the absolute target. In mode A the orientation
        # is locked to the hole frame (rpy 0) instead.
        insert_primitive = RuntimeOriginMoveDeltaPrimitiveConfig(
            task_frame=TaskFrame(
                target=[0.0] * 6,
                space=ControlSpace.TASK,
                control_mode=[ControlMode.POS] * 6,
                # Learn translation only; orientation is held.
                policy_mode=[PolicyMode.RELATIVE] * 3 + [None] * 3,
                controller_overrides=_compliant_overrides(self.insert_wrench_limits),
                origin=insert_origin,
                min_pose=insert_min_pose,
                max_pose=insert_max_pose,
            ),
            delta=[0.0] * 6,
            origin_runtime_key=MEASURED_START_POSE_KEY if measure_clamp else None,
            absolute_axes=["rx", "ry", "rz"] if origin_measured or hold_start_orientation else [],
            processor=_processor(
                self.fps,
                holding_gripper,
                self.foot_switch_event,
                self.teleop_frame,
                ee_pos_axes=pose_axes,
                crop_params_dict=crop,
            ),
            policy=_insert_sac_policy(pose_min=pose_min, pose_max=pose_max, **policy_kwargs),
            notes="Compliant xyz insertion; press success once the peg is seated.",
            task_description="insert peg into hole",
        )

        retract_primitive = OpenLoopTrajectoryPrimitiveConfig(
            task_frame=TaskFrame(
                target=[0.0] * 6,
                space=ControlSpace.TASK,
                control_mode=[ControlMode.POS] * 6,
                policy_mode=[None] * 6,
                controller_overrides=_compliant_overrides(self.teleop_wrench_limits),
            ),
            trajectory=OpenLoopTrajectorySpec(
                delta=[0.0, 0.0, -float(self.retract_distance_m), 0.0, 0.0, 0.0],
                frame="ee",
                duration_s=float(self.retract_duration_s),
            ),
            processor=_processor(self.fps, holding_gripper, self.foot_switch_event, crop_params_dict=crop),
            notes="Scripted pull-out along the tool axis (tool -z).",
        )

        lever_enabled = abs(float(self.lever_angle_deg)) > 0.0
        # Successful inserts go through the lever primitive (if enabled), time-outs straight to retract.
        success_target = "lever" if lever_enabled else "retract"
        self.primitives = {
            "reset": reset_primitive,
            "insert": insert_primitive,
            "retract": retract_primitive,
        }
        insert_success_transitions = []
        if origin_measured:
            insert_success_transitions.append(
                OnTargetPoseReached(
                    source="insert",
                    target=success_target,
                    axes=["z"],
                    tolerance=float(self.seated_depth_tolerance_m),
                    additional_reward=1.0,
                    reason="seated",
                )
            )
        if self.success_classifier_path:
            classifier = RewardClassifierTransition(
                source="insert",
                target=success_target,
                pretrained_path=self.success_classifier_path,
                threshold=float(self.success_classifier_threshold),
                additional_reward=1.0,
                device=policy_device,
            )
            if self.success_max_force_z_n is None:
                insert_success_transitions.append(classifier)
            else:
                force_gate = OnObservationThreshold(
                    source="insert",
                    target=success_target,
                    obs_key=f"{DEFAULT_ROBOT_NAME}.z.ee_wrench",
                    threshold=float(self.success_max_force_z_n),
                    operator="le",
                )
                insert_success_transitions.append(
                    AllOf(
                        source="insert",
                        target=success_target,
                        conditions=[force_gate, classifier],
                        additional_reward=1.0,
                        reason="classifier_and_force",
                    )
                )
        insert_success_transitions += [
            OnSuccess(source="insert", target=success_target, additional_reward=1.0),
            OnTimeLimit(
                source="insert",
                target="retract",
                max_steps=int(self.insert_max_duration_s * self.fps),
            ),
        ]

        # Without a start move, every episode starts from the teleop reset primitive.
        entry = "approach" if has_start_move else "insert"
        if has_start_move:
            self.primitives["approach"] = approach_primitive
        abort_sources = ("approach", "insert", "retract") if has_start_move else ("insert", "retract")
        lever_transitions = []
        if lever_enabled:
            axis_index = {"rx": 3, "ry": 4, "rz": 5}[self.lever_axis]
            lever_delta = [0.0] * 6
            lever_delta[axis_index] = float(np.radians(self.lever_angle_deg))
            # Anchored at the insert origin so the interpolated Euler angles stay near zero (no +-pi wrap).
            # An "ee" delta keeps the TCP position, i.e. the rotation pivots about the tool tip.
            self.primitives["lever"] = RandomizedOpenLoopTargetPrimitiveConfig(
                task_frame=TaskFrame(
                    target=[0.0] * 6,
                    space=ControlSpace.TASK,
                    control_mode=[ControlMode.POS] * 6,
                    policy_mode=[None] * 6,
                    controller_overrides=_compliant_overrides(self.teleop_wrench_limits),
                    origin=list(insert_origin),
                ),
                trajectory=OpenLoopTrajectorySpec(delta=lever_delta, frame="ee", duration_s=float(self.lever_duration_s)),
                origin_runtime_key=MEASURED_START_POSE_KEY if measure_clamp else None,
                processor=_processor(self.fps, holding_gripper, self.foot_switch_event, crop_params_dict=crop),
                notes="Scripted rotation about the tool tip after a successful insert (e.g. levering the latch).",
            )
            abort_sources = (*abort_sources, "lever")
            lever_transitions = [OnSuccess(source="lever", target="retract", success_key="primitive_complete")]
        clamp_transitions = []
        after_retract = "approach" if has_start_move else "reset"
        if measure_clamp:
            from experiments.envs import clamp_pose

            # Scan pose as the frame origin: the move is a small relative rotation, no Euler wrap.
            scan_origin = clamp_pose.euler_pose_from_matrix(
                clamp_pose.matrix_from_rotvec_pose(clamp_calibration["scan_tcp_pose_rotvec"])
            )
            self.primitives["scan"] = OpenLoopTrajectoryPrimitiveConfig(
                task_frame=TaskFrame(
                    target=[0.0] * 6,
                    space=ControlSpace.TASK,
                    control_mode=[ControlMode.POS] * 6,
                    policy_mode=[None] * 6,
                    controller_overrides=_compliant_overrides(self.teleop_wrench_limits),
                    origin=scan_origin,
                ),
                trajectory=OpenLoopTrajectorySpec(target=[0.0] * 6, frame="task", duration_s=float(self.scan_move_duration_s)),
                processor=_processor(self.fps, holding_gripper, self.foot_switch_event, crop_params_dict=crop),
                notes="Scripted move to the pose the D405 sees the clamp from.",
            )
            self.primitives["measure"] = MeasureClampStartPrimitiveConfig(
                task_frame=TaskFrame(
                    target=[0.0] * 6,
                    space=ControlSpace.TASK,
                    control_mode=[ControlMode.POS] * 6,
                    policy_mode=[None] * 6,
                    controller_overrides=_compliant_overrides(self.teleop_wrench_limits),
                    origin=scan_origin,
                ),
                calibration_path=str(self.clamp_start_calibration),
                robot_ip=self.robot_ip,
                hand_eye_path=self.clamp_hand_eye_path,
                handover_camera_names=["wrist"] if wrist_policy_camera else [],
                processor=_processor(self.fps, holding_gripper, self.foot_switch_event, crop_params_dict=crop),
                notes="Measures the clamp and stores the start pose in front of the latch.",
            )
            abort_sources = ("scan", "measure", *abort_sources)
            clamp_transitions = [
                OnSuccess(source="scan", target="measure", success_key="primitive_complete"),
                OnSuccess(source="measure", target="approach", success_key="primitive_complete"),
                # Measurement failed: back to the operator.
                OnTimeLimit(source="measure", target="reset", max_steps=1, reason="clamp_not_found"),
            ]
            entry = "scan"
            if self.rescan_every_episode:
                after_retract = "scan"
        # Wait for the arm to settle after the timed approach, then insert anyway after the timeout.
        approach_transitions = [
            AllOf(
                source="approach",
                target="insert",
                conditions=[
                    OnSuccess(source="approach", target="insert", success_key="primitive_complete"),
                    OnRobotSettled(
                        source="approach",
                        target="insert",
                        max_linear_speed=float(self.approach_settle_max_linear_speed_m_s),
                        max_angular_speed=float(self.approach_settle_max_angular_speed_rad_s),
                    ),
                ],
                reason="approach_settled",
            ),
            OnTimeLimit(
                source="approach",
                target="insert",
                max_steps=int((start_duration_s + self.approach_settle_timeout_s) * self.fps),
                reason="approach_settle_timeout",
            ),
        ]
        # Abort edges come first so "r" always wins over the regular edges.
        self.transitions = [
            *(
                OnEvent(source=source, target="reset", event_key=ABORT_TO_RESET_EVENT, reason="abort")
                for source in abort_sources
            ),
            OnSuccess(source="reset", target=entry),
            *(approach_transitions if has_start_move else []),
            *clamp_transitions,
            *insert_success_transitions,
            *lever_transitions,
            # With a start move, episodes repeat without the operator.
            OnSuccess(source="retract", target=after_retract, success_key="primitive_complete"),
        ]

        super().__post_init__()


__all__ = [
    "MeasureClampStartPrimitiveConfig",
    "RandomizedOpenLoopTargetPrimitiveConfig",
    "RuntimeOriginMoveDeltaPrimitiveConfig",
    "UR5ePegInsertionEnvConfig",
]
