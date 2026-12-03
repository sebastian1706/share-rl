"""Experiment MP-Net config for a UR5e peg-in-hole insertion (teleop first, RL later)."""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from pathlib import Path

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
)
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
    device: str,
    online_steps: int,
    online_buffer_capacity: int,
    offline_buffer_capacity: int,
) -> SACConfig:
    """SAC for the insert primitive; normalization ranges come from its bounds and limits.

    Insert state = TCP pose channels (``pose_min``/``pose_max``), TCP twist (6), wrench (6);
    action = xyz TCP velocity in the insert task frame (3), the channels the SpaceMouse records.
    """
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
            ACTION: {"min": [-max_speed_m_s] * 3, "max": [max_speed_m_s] * 3},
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

    def resolve_trajectory(self, entry_context):
        start_pose, goal_pose = super().resolve_trajectory(entry_context)
        for name, pose in goal_pose.items():
            goal_pose[name] = [
                float(value + random.uniform(-noise, noise))
                for value, noise in zip(pose, self.target_noise)
            ]
        return start_pose, goal_pose


@EnvConfig.register_subclass("ur5e_peg_insertion")
@dataclass
class UR5ePegInsertionEnvConfig(ManipulationPrimitiveNetConfig):
    """Teleop near the (possibly tilted) hole, move to a start pose, insert, pull out.

    Graph with a start pose (mode B ``start_pose`` or mode A measured ``insert_origin``):
        reset --success--> approach --complete--> insert --success/time limit--> retract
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
    # Uniform offset of the start pose per episode, lateral to the tool axis.
    start_xy_noise_m: float = 0.003
    start_move_duration_s: float = 4.0
    # Reward classifier checkpoint (train_reward_classifier.py) used as success detector in insert.
    # Use an image-only classifier: one trained with --use-state learns the seated xy position and
    # goes blind when the clamp shifts. Validated: outputs/reward_classifier/peg_c_img/checkpoints/003000.
    success_classifier_path: str | None = None
    success_classifier_threshold: float = 0.7
    # The classifier alone fires once the peg is in the slot (13-15 mm); success additionally needs
    # this depth along the start pose's tool z (seated: 17-19 mm). The image rules out "deep but
    # beside the latch", the depth rules out "in the slot but not seated". None disables the gate.
    success_min_depth_m: float | None = 0.0165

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
        # Start closed so a held peg is not dropped when the script starts.
        self.teleop = SpaceMouseConfig(
            action_scale=action_scale,
            initial_gripper_pos=self.closed_gripper_position,
            # Touching the SpaceMouse takes over from the insert policy (human-in-the-loop RL).
            include_intervention_event=True,
        )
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
            if self.start_pose is not None:
                # Anchor insert (and approach) at the start pose, like the hole frame in mode A:
                # pose, actions and bounds are relative to it along the tool axes, orientation
                # stays near zero (no +-pi wrap), and the first insert observation is expressed in
                # the same frame as approach's last one.
                insert_origin = list(self.start_pose)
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
            has_start_move = self.start_pose is not None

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
            processor=_processor(self.fps, holding_gripper, self.foot_switch_event, crop_params_dict=crop),
            notes="Scripted move to a randomized start pose in front of the hole.",
        )

        # move_delta with a zero delta resolves non-absolute fixed axes to the entry pose;
        # a plain primitive would drive them to the absolute target. In mode A the orientation
        # is locked to the hole frame (rpy 0) instead.
        insert_primitive = MoveDeltaPrimitiveConfig(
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
                    target="retract",
                    axes=["z"],
                    tolerance=float(self.seated_depth_tolerance_m),
                    additional_reward=1.0,
                    reason="seated",
                )
            )
        if self.success_classifier_path:
            classifier = RewardClassifierTransition(
                source="insert",
                target="retract",
                pretrained_path=self.success_classifier_path,
                threshold=float(self.success_classifier_threshold),
                additional_reward=1.0,
                device=policy_device,
            )
            if self.success_min_depth_m is None or self.use_hole_frame:
                insert_success_transitions.append(classifier)
            else:
                # Insert is anchored at the start pose, so its pose channels are relative to it.
                min_depth = OnObservationThreshold(
                    source="insert",
                    target="retract",
                    obs_key=f"{DEFAULT_ROBOT_NAME}.z.ee_pos",
                    threshold=float(self.success_min_depth_m),
                    operator="ge",
                )
                insert_success_transitions.append(
                    AllOf(
                        source="insert",
                        target="retract",
                        conditions=[min_depth, classifier],
                        additional_reward=1.0,
                        reason="classifier_and_depth",
                    )
                )
        insert_success_transitions += [
            OnSuccess(source="insert", target="retract", additional_reward=1.0),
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
        # Abort edges come first so "r" always wins over the regular edges.
        self.transitions = [
            *(
                OnEvent(source=source, target="reset", event_key=ABORT_TO_RESET_EVENT, reason="abort")
                for source in abort_sources
            ),
            OnSuccess(source="reset", target=entry),
            *(
                [OnSuccess(source="approach", target="insert", success_key="primitive_complete")]
                if has_start_move
                else []
            ),
            *insert_success_transitions,
            # With a start move, episodes repeat without the operator.
            OnSuccess(source="retract", target="approach" if has_start_move else "reset", success_key="primitive_complete"),
        ]

        super().__post_init__()


__all__ = ["RandomizedOpenLoopTargetPrimitiveConfig", "UR5ePegInsertionEnvConfig"]
