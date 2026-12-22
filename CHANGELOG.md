# Changelog

Notable changes to share-rl on the `peg-insertion` branch, newest first.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

- **Breaking (peg insertion):** the insert policy state no longer contains the TCP pose. New
  field `policy_pose_axes` (default `[]`) selects the pose channels. The state is now twist (6)
  and wrench (6): 12 values instead of 18.
  - With x/y in the state the policy learned the seated position from the numbers and ignored
    the wrist image, so it failed as soon as the clamp moved on the rail.
  - z (depth from the start pose) was dropped too: it shifts with the start pose, the
    FoundationPose measurement, clamp play and rail torsion. The seated depth varied between
    1 and 15 mm across sessions.
  - Pass `--env.policy_pose_axes='[z]'` for the 13-dim datasets and checkpoints of 2026-12-18
    to 2026-12-21, or `'[x,y,z,rx,ry,rz]'` for the 18-dim ones recorded before.
  - To convert a dataset, drop state index 0 (13-dim) or keep indices 6-17 (18-dim). A SAC
    checkpoint is converted by dropping the matching input columns of
    `actor.encoder.state_encoder.0.weight` (and of its Adam moments in the critic optimizer
    state) and the matching entries of the state normalizer.
- **Breaking (peg insertion):** the insert success gate uses the contact force instead of the
  depth. `success_min_depth_m` and `success_max_depth_m` are removed; the new field
  `success_max_force_z_n` (default -10 N) requires the TCP force along the tool z at or below
  that value, together with the reward classifier. The clamp has play and the rail twists, so
  the seated depth relative to the start pose varied by several millimetres and the depth window
  rejected real successes. Seated, the tip pushes against the slot bottom at -13 to -18 N; free in
  the slot or beside the latch the force is about 0 N. Pass `--env.success_max_force_z_n=null`
  for the classifier alone.
- New field `policy_max_lateral_speed_m_s` (default 0.01 m/s) caps the insert policy's x/y
  speed below its z speed (`policy_max_speed_m_s`, 0.02 m/s). Without the cap, early policies
  made large lateral moves unrelated to the wrist image and lost the slot. Only the policy output
  is capped; SpaceMouse interventions keep their full speed. Checkpoints trained with the old
  range interpret x/y actions at half the scale: start a fresh run, or pass
  `--env.policy_max_lateral_speed_m_s=0.02` to keep the old range.
- `start_xy_noise_m` default raised from 0.003 to 0.006 m. The larger lateral offset of the
  start pose makes the policy find the slot in the wrist image.
- `wrist_camera_crop` defaults to `[20, 345, 200, 200]`, a crop tight around the screwdriver tip
  and the clamp face. It is tied to the wrist camera mount of 2026-12-18: re-check it when the
  mount changes.
- `clamp_pose` looks for the object_perception_ros checkout (`PERCEPTION_DIR`) and the hand-eye
  calibrations (`HAND_EYE_DIR`, `lerobot_ur/outputs/hand_eye`) under `~/Projects`. It falls back
  to the previous `~/Documents` location when only that exists.
- The measure primitive no longer rejects a start pose far from the calibrated one; the field
  `max_start_shift_m` (default 5 cm) is removed. The clamp may sit anywhere on the rail, and the
  distance is still logged. The rotation check (`max_rotation_deg`) stays.
- `clamp_pose.measure_object_in_base` accepts a position spread up to 2 mm (`max_jitter_mm`,
  was 1 mm); measurements with 1.2 mm spread were rejected although the pose was right.

### Added

- `OnRobotSettled` transition: fires once the TCP twist is below a linear and angular speed limit.
- Peg insertion: `approach` hands over to `insert` only once the timed move is complete and the TCP has
  settled (`approach_settle_max_linear_speed_m_s=0.01`, `approach_settle_max_angular_speed_rad_s=0.05`),
  or after `approach_settle_timeout_s=3.0`. After the long move from the scan pose the lagging compliant
  arm entered insert at 40-60 mm/s and 0.35 rad/s, and the first episode after every measurement failed.
- `wrist_camera_fps` (default 30): color rate of the D405 wrist camera at 848x480. Pass
  `--env.wrist_camera_fps=10` when the D405 is on USB 2, where 30 fps is not available at this
  resolution. The image is unchanged, so existing demos and reward classifiers still fit; the
  10 Hz control loop then waits for each new frame.
- Clamp measurement resolves the 180 deg symmetry of the clamp mesh about its z axis
  (`clamp_pose.resolve_z_flip`, `clamp_pose.calibrated_object_pose`). FoundationPose may return
  either orientation; the one closer to the calibrated pose is used.
- `MeasureClampStartPrimitiveConfig.max_rotation_deg` (default 15). A measured clamp rotated
  further from the calibration is rejected.
- `train_reward_classifier.py`: `--extra-roots` adds datasets labeled like `--dataset-root`
  (e.g. RL online buffers with corrected rewards), `--negative-roots` adds datasets used only as
  negatives (`--negative-skip-tail` frames before a reward are left out).
- `train_reward_classifier.py --seated-force-z` (e.g. -10): the positives of a successful episode
  also cover its seated end, the contiguous last frames whose tool-z force is at or below the
  value (`--force-z-index`, `--seated-max-tail`). Operators hold the seated peg for 4-24 steps
  before pressing success; with only `--positive-tail` those identical frames were negatives.
  Seated frames of episodes without reward are left out (label unknown).
- Image-only classifier training drops the state from the batch, so datasets with different
  state layouts (e.g. 12- and 13-dim) can be combined.

### Fixed

- `share-record` called `mp_net.stop()` after every transition. After a scripted move (approach,
  measure) that reset the compliant controller's target to the current pose, so the arm stopped
  short of the start pose and insert began off target (seen as an offset after measure). The
  stop now only runs when an episode of the finished primitive is saved, as the safety hold
  during saving intended; scripted edges continue like in the actor.
- The learner deleted its online replay dataset (`<output_dir>/<primitive>/dataset`) before
  rewriting it at every checkpoint; a second Ctrl+C during the final save left a few frames and
  lost the rest (twice on 2026-12-22). It now writes to `dataset.saving` and swaps it in only when
  complete; a swap cut between its two renames is undone from `dataset.previous` on the next resume.
  An empty buffer no longer removes the saved dataset.
- MP-Net ran a primitive's `on_entry` twice per transition: once in `step()` when the edge fired
  and again in the caller's following `reset()`. The clamp measure primitive therefore measured
  twice (two camera handovers, ~15-20 s each) and randomized starts drew their noise twice.
  `reset()` now returns the transition `step()` already entered; the reset-path walk no longer
  re-enters either. Regression test in `test_manipulation_primitive_net_step.py`.
- Primitive observations wait up to 1 s for a camera frame (`CAMERA_READ_TIMEOUT_MS`) instead of
  LeRobot's 200 ms. A short stall of the D405 right after the measure primitive handed it back
  crashed the actor with `TimeoutError`.
- `pyproject.toml` caps LeRobot below 0.6. A fresh `pip install -e .` pulled LeRobot 0.7.1; since
  0.6, SAC and the reward classifier are no longer under `lerobot.policies.sac`, so the peg
  insertion env failed on import. LeRobot 0.5.1 has them.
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
