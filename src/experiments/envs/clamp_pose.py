"""Clamp pose from object_perception_ros (FoundationPose) and the start pose tied to it.

Chain: base -> TCP (RTDE) -> flange (pendant TCP offset) -> D405 (hand_eye.json, eye-in-hand)
-> object (/object_pose/pose from the perception container).

The insert policy learned to start from a pose in front of the latch. ``calibrate`` stores that
start pose in the object frame once; at run time the measured object pose maps it back to the
robot base, so the start pose follows the clamp.

Calibrate (clamp in place, perception running on the D405, robot at the scan pose):
    python -m experiments.envs.clamp_pose --out outputs/clamp_start/gw92_3.json
"""

from __future__ import annotations

import argparse
import json
import logging
import socket
import struct
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


def _projects_or_documents(relative: str) -> Path:
    """``~/Projects/<relative>``, or the older ``~/Documents/<relative>`` when only that exists."""
    projects = Path.home() / "Projects" / relative
    documents = Path.home() / "Documents" / relative
    return documents if documents.is_dir() and not projects.is_dir() else projects


# object_perception_ros checkout and lerobot_ur hand-eye calibrations.
PERCEPTION_DIR = _projects_or_documents("object_perception_ros")
HAND_EYE_DIR = _projects_or_documents("lerobot_ur/outputs/hand_eye")


# ---- pose conversions (share task-frame poses are world xyz + extrinsic xyz Euler) ----


def matrix_from_rotvec_pose(pose) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = Rotation.from_rotvec(np.asarray(pose[3:], dtype=float)).as_matrix()
    out[:3, 3] = pose[:3]
    return out


def matrix_from_euler_pose(pose) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = Rotation.from_euler("xyz", np.asarray(pose[3:], dtype=float)).as_matrix()
    out[:3, 3] = pose[:3]
    return out


def euler_pose_from_matrix(matrix: np.ndarray) -> list[float]:
    euler = Rotation.from_matrix(matrix[:3, :3]).as_euler("xyz")
    return [float(v) for v in (*matrix[:3, 3], *euler)]


# ---- robot and perception I/O ----


def read_tcp_offset(robot_ip: str) -> np.ndarray:
    """Active pendant TCP offset [x, y, z, rx, ry, rz] via a raw RTDE output recipe.

    ur_rtde only exposes it through RTDEControlInterface, which would take over the robot.
    """

    def send(sock, kind, payload=b""):
        sock.sendall(struct.pack(">HB", 3 + len(payload), ord(kind)) + payload)

    def recv(sock):
        size, kind = struct.unpack(">HB", sock.recv(3, socket.MSG_WAITALL))
        return chr(kind), sock.recv(size - 3, socket.MSG_WAITALL) if size > 3 else b""

    with socket.create_connection((robot_ip, 30004), timeout=3) as sock:
        send(sock, "V", struct.pack(">H", 2))
        if recv(sock)[1][0] != 1:
            raise RuntimeError("RTDE protocol v2 rejected")
        send(sock, "O", struct.pack(">d", 10.0) + b"tcp_offset")
        recipe = recv(sock)[1][0]
        send(sock, "S")
        recv(sock)
        while True:
            kind, body = recv(sock)
            if kind == "U" and body[0] == recipe:
                offset = struct.unpack(">6d", body[1:49])
                break
        send(sock, "P")
    return np.array(offset, dtype=float)


def read_tcp_pose(robot_ip: str) -> tuple[np.ndarray, float]:
    """Current TCP pose (rotvec) and TCP speed [m/s] from a separate read-only RTDE client."""
    import rtde_receive

    receiver = rtde_receive.RTDEReceiveInterface(robot_ip, 10.0, ["actual_TCP_pose", "actual_TCP_speed"])
    try:
        pose = np.array(receiver.getActualTCPPose(), dtype=float)
        speed = float(np.linalg.norm(receiver.getActualTCPSpeed()[:3]))
    finally:
        receiver.disconnect()
    return pose, speed


def load_hand_eye(path: str | Path | None = None) -> tuple[np.ndarray, Path]:
    """Flange -> D405 color optical frame; default: newest calibration in lerobot_ur."""
    path = Path(path) if path else max(HAND_EYE_DIR.glob("*/hand_eye.json"))
    payload = json.loads(path.read_text())
    if payload.get("parent_frame") != "tool0":
        raise ValueError(f"{path}: expected an eye-in-hand calibration (parent_frame tool0)")
    return np.array(payload["matrix"], dtype=float), path


def _perception_exec(command: str, perception_dir: Path, timeout: float | None = None) -> str:
    args = ["docker", "compose", "-f", str(perception_dir / "compose.yaml"), "exec", "-T", "perception",
            "bash", "-c", f"source /opt/ros/jazzy/setup.bash && {command}"]
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout).stdout


def _compose(args: list[str], perception_dir: Path, timeout: float = 60.0) -> None:
    command = ["docker", "compose", "-f", str(perception_dir / "compose.yaml"), *args]
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(command)} failed:\n{result.stderr}")


def start_camera_service(perception_dir: Path, service: str = "camera", timeout_s: float = 20.0) -> None:
    """Start the RealSense container and wait until it publishes aligned depth.

    The perception container (segmentation + FoundationPose) must already be running: it
    loads its models once and is only fed frames by the camera container started here.
    """
    running = subprocess.run(
        ["docker", "compose", "-f", str(perception_dir / "compose.yaml"), "ps", "--status", "running", "--services"],
        capture_output=True, text=True, timeout=30,
    ).stdout.split()
    if "perception" not in running:
        raise RuntimeError(
            f"perception container is not running; start it once and leave it up: "
            f"cd {perception_dir} && docker compose up -d perception"
        )
    _compose(["up", "-d", service], perception_dir)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        out = _perception_exec(
            "timeout 3 ros2 topic echo --once --no-arr /camera/camera/aligned_depth_to_color/image_raw",
            perception_dir,
            timeout=10,
        )
        if "header" in out:
            return
    raise RuntimeError(f"camera service '{service}' published no aligned depth within {timeout_s:.0f} s")


def stop_camera_service(perception_dir: Path, service: str = "camera") -> None:
    """Stop the RealSense container so another process can open the camera."""
    _compose(["stop", service], perception_dir)


def reset_tracking(perception_dir: Path, wait_s: float) -> None:
    """Make the pose node re-segment and re-register (tracking can drift while the arm moves)."""
    out = _perception_exec("ros2 service call /object_pose/reset std_srvs/srv/Trigger", perception_dir, 30)
    if "success=True" not in out:
        raise RuntimeError(f"/object_pose/reset failed - is the perception container running?\n{out}")
    time.sleep(wait_s)


def read_object_poses(seconds: float, perception_dir: Path) -> list[np.ndarray]:
    """Object poses in the camera frame (4x4) received during ``seconds``."""
    out = _perception_exec(f"timeout {seconds} ros2 topic echo --csv /object_pose/pose", perception_dir)
    poses = []
    for line in out.splitlines():
        try:
            x, y, z, qx, qy, qz, qw = (float(v) for v in line.split(",")[-7:])
        except ValueError:
            continue
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        pose[:3, 3] = (x, y, z)
        poses.append(pose)
    return poses


def average_poses(poses: list[np.ndarray]) -> tuple[np.ndarray, float, float]:
    """Mean pose (SVD rotation mean) and its spread in mm (translation std) / deg (max deviation)."""
    translations = np.array([p[:3, 3] for p in poses])
    u, _, vt = np.linalg.svd(np.sum([p[:3, :3] for p in poses], axis=0))
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    mean = np.eye(4)
    mean[:3, :3], mean[:3, 3] = rotation, translations.mean(axis=0)
    jitter_mm = 1e3 * float(np.linalg.norm(translations.std(axis=0)))
    jitter_deg = max(float(np.degrees(Rotation.from_matrix(rotation.T @ p[:3, :3]).magnitude())) for p in poses)
    return mean, jitter_mm, jitter_deg


def measure_object_in_base(
    robot_ip: str,
    hand_eye_path: str | Path | None = None,
    perception_dir: Path = PERCEPTION_DIR,
    seconds: float = 1.5,
    reset_wait_s: float = 4.0,
    max_jitter_mm: float = 2.0,
    max_jitter_deg: float = 2.0,
    max_tcp_motion_mm: float = 2.0,
    max_tcp_motion_deg: float = 1.0,
) -> np.ndarray:
    """Object pose in the robot base frame (4x4), measured while the arm stands still."""
    flange_camera, _ = load_hand_eye(hand_eye_path)
    tcp_flange = np.linalg.inv(matrix_from_rotvec_pose(read_tcp_offset(robot_ip)))
    tcp_pose, speed = read_tcp_pose(robot_ip)
    if speed > 0.005:
        raise RuntimeError("robot is moving; the object pose needs the arm at rest")
    reset_tracking(perception_dir, reset_wait_s)
    poses = read_object_poses(seconds, perception_dir)
    tcp_pose_after, _ = read_tcp_pose(robot_ip)
    # The compliant (force mode) hold jitters by fractions of a mm, so only reject real motion.
    moved_mm = 1e3 * float(np.linalg.norm(tcp_pose_after[:3] - tcp_pose[:3]))
    turned_deg = float(np.degrees((Rotation.from_rotvec(tcp_pose[3:]).inv() * Rotation.from_rotvec(tcp_pose_after[3:])).magnitude()))
    logger.info("TCP during measurement: moved %.2f mm / %.2f deg", moved_mm, turned_deg)
    if moved_mm > max_tcp_motion_mm or turned_deg > max_tcp_motion_deg:
        raise RuntimeError(f"robot moved during the object pose measurement ({moved_mm:.2f} mm / {turned_deg:.2f} deg)")
    base_tcp = matrix_from_rotvec_pose(tcp_pose)
    base_tcp[:3, 3] = 0.5 * (tcp_pose[:3] + tcp_pose_after[:3])
    if len(poses) < 5:
        raise RuntimeError(f"only {len(poses)} object poses received; is the clamp tracked (viewer)?")
    camera_object, jitter_mm, jitter_deg = average_poses(poses)
    logger.info(
        "Object pose: %d samples, spread %.2f mm / %.2f deg, %.0f mm from the camera",
        len(poses), jitter_mm, jitter_deg, 1e3 * np.linalg.norm(camera_object[:3, 3]),
    )
    if jitter_mm > max_jitter_mm or jitter_deg > max_jitter_deg:
        raise RuntimeError(f"object pose too noisy ({jitter_mm:.2f} mm / {jitter_deg:.2f} deg)")
    return base_tcp @ tcp_flange @ flange_camera @ camera_object


# ---- calibration file ----


def load_calibration(path: str | Path) -> dict:
    """Calibration written by ``main``: scan pose, calibrated start pose, start pose in the object frame."""
    payload = json.loads(Path(path).read_text())
    payload["start_in_object"] = np.array(payload["start_in_object"], dtype=float)
    return payload


def calibrated_object_pose(calibration: dict) -> np.ndarray:
    """Object pose in the base frame at calibration time."""
    return matrix_from_euler_pose(calibration["start_pose"]) @ np.linalg.inv(calibration["start_in_object"])


def resolve_z_flip(base_object: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, bool, float]:
    """Pick between the pose and its 180 deg turn about the object z axis, closest to ``reference``.

    The clamp mesh is symmetric under that turn apart from the latch, so FoundationPose may
    return either; the clamp always sits the same way round on the rail. Returns the chosen
    pose, whether it was flipped, and its remaining rotation to the reference in degrees.
    """
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    candidates = [(base_object, False), (base_object @ flip, True)]

    def angle_deg(pose: np.ndarray) -> float:
        return float(np.degrees(Rotation.from_matrix(reference[:3, :3].T @ pose[:3, :3]).magnitude()))

    pose, flipped = min(candidates, key=lambda candidate: angle_deg(candidate[0]))
    return pose, flipped, angle_deg(pose)


def start_pose_from_object(base_object: np.ndarray, start_in_object: np.ndarray) -> list[float]:
    """Start pose (world xyz + extrinsic xyz Euler) for a measured object pose."""
    return euler_pose_from_matrix(base_object @ start_in_object)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="calibration JSON to write")
    parser.add_argument("--robot-ip", default="192.168.12.240")
    parser.add_argument("--hand-eye", type=Path, default=None, help="hand_eye.json (default: newest in lerobot_ur)")
    parser.add_argument("--object", default="gw92_3", help="object name, stored for reference")
    parser.add_argument("--start-pose", type=float, nargs=6, default=None,
                        help="start pose (world xyz + extrinsic xyz Euler) instead of teaching it by hand")
    args = parser.parse_args()

    scan_pose, _ = read_tcp_pose(args.robot_ip)
    print(f"Scan pose (TCP, rotvec): {np.round(scan_pose, 4).tolist()}")
    base_object = measure_object_in_base(args.robot_ip, args.hand_eye)

    if args.start_pose is None:
        input("Move the peg to the start pose in front of the latch (freedrive / pendant), "
              "as during training, then press Enter ... ")
        start_tcp, speed = read_tcp_pose(args.robot_ip)
        if speed > 0.001:
            raise SystemExit("robot is moving")
        base_start = matrix_from_rotvec_pose(start_tcp)
    else:
        base_start = matrix_from_euler_pose(args.start_pose)
    start_in_object = np.linalg.inv(base_object) @ base_start
    print(f"Start pose (world xyz + Euler): {np.round(euler_pose_from_matrix(base_start), 4).tolist()}")
    print(f"Start in object frame: xyz {np.round(1e3 * start_in_object[:3, 3], 1).tolist()} mm")

    _, hand_eye_path = load_hand_eye(args.hand_eye)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "object": args.object,
        "created": datetime.now().isoformat(timespec="seconds"),
        "hand_eye": str(hand_eye_path),
        "scan_tcp_pose_rotvec": [float(v) for v in scan_pose],
        "start_pose": euler_pose_from_matrix(base_start),
        "start_in_object": start_in_object.tolist(),
    }, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
