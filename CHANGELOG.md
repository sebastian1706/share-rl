# Changelog

Notable changes to share-rl on the `peg-insertion` branch, newest first.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

- **Breaking (peg insertion):** the insert policy state no longer contains the TCP x/y position
  or the orientation by default. New field `policy_pose_axes` (default `["z"]`) selects the pose
  channels. The state is now z (depth), twist (6) and wrench (6): 13 values instead of 18.
  With x/y in the state the policy learned the seated position from the numbers and ignored the
  wrist image, so it failed as soon as the clamp moved on the rail.
  - Pass `--env.policy_pose_axes='[x,y,z,rx,ry,rz]'` to keep using 18-dim datasets and
    checkpoints recorded before 2026-12-18.
  - To convert an old 18-dim dataset, keep state indices 2 and 6-17.
  - The depth gates (`success_min_depth_m` / `success_max_depth_m`) still read z from the
    observation and work as before.
- `start_xy_noise_m` default raised from 0.003 to 0.006 m. The larger lateral offset of the
  start pose makes the policy find the slot in the wrist image.
- `wrist_camera_crop` defaults to `[20, 345, 200, 200]`, a crop tight around the screwdriver tip
  and the clamp face. It is tied to the wrist camera mount of 2026-12-18: re-check it when the
  mount changes.

### Added

- Clamp measurement resolves the 180 deg symmetry of the clamp mesh about its z axis
  (`clamp_pose.resolve_z_flip`, `clamp_pose.calibrated_object_pose`). FoundationPose may return
  either orientation; the one closer to the calibrated pose is used.
- `MeasureClampStartPrimitiveConfig.max_rotation_deg` (default 15). A measured clamp rotated
  further from the calibration is rejected.

### Fixed

- `clamp_pose.start_camera_service` checks that the perception container is running and fails
  with a clear message instead of hanging during measure.

## 2026-12-16: FoundationPose start pose, wrist camera, lever step (`5fe2cae`)

### Added

- `clamp_pose.py`:
  - Reads the clamp pose from object_perception_ros (`/object_pose/pose`) and converts it to the
    base frame via the hand-eye calibration and the TCP offset.
  - Calibration CLI that stores the scan pose and the start pose in the clamp frame.
  - Helpers that hand the camera over between share-rl and the perception container.
- Scan and measure primitives (`clamp_start_calibration`): after reset the robot moves to the
  scan pose, measures the clamp, and anchors approach and insert at the measured start pose.
  `rescan_every_episode` measures again after every retract.
- `policy_camera="d405"`: the D405 wrist camera is the policy image. It moves with the tool, so
  the image is relative to the peg. During measure the D405 is handed to the perception
  container.
- Lever primitive (`lever_angle_deg`): rotates about the tool tip after a successful insert.
- `success_max_depth_m`: upper depth gate combined with the reward classifier.
- `teleop_rotation_axes`: selects which SpaceMouse rotation axes stay active.

## 2026-12-03: UR5e peg insertion experiment (`81c7af9`)

### Added

- `ur5e_peg_insertion` env (`src/experiments/envs/peg_insertion.py`), HIL-SERL style:
  - fixed start pose and a compliant insert primitive at 10 Hz;
  - SAC with a frozen ResNet-10 encoder, low initial temperature and a 0.02 m/s action range;
  - success when the image-only reward classifier fires and a minimum insertion depth is
    reached;
  - foot switch as success fallback, key `r` aborts to reset.
- `src/experiments/__init__.py` registers the experiment env types on import.

## 2026-12-03: HIL RL tooling for real-robot insertion (`9f6d06d`)

### Added

- Actor logs the intervention rate per episode.
- SpaceMouse:
  - optional TCP-frame teleop (`TeleopToolFrameProcessorStep`, `processor.teleop_frame`);
  - `IS_INTERVENTION` is set on deflection;
  - the initial gripper state is honored.
- `train_reward_classifier.py`: `--exclude-episodes` and `--random-shift` augmentation.

### Changed

- Learner:
  - streams offline demos frame by frame, which lowers peak RAM;
  - subsamples demos recorded at a higher rate than the env (stride, mean action);
  - fails early when the demos do not fit the offline buffer;
  - writes a checkpoint on shutdown.
- `OpenLoopTrajectoryPrimitive` sends intermediate substeps without waiting for an observation
  each time.

### Fixed

- `share-design-constraints` entry point.
- Foot switch is released (ungrabbed) on shutdown.
- Typos and leftover debug prints.
