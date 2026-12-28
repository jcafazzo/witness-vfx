"""Coordinate frames shared by every stage (numpy only, so Blender can import it).

world   ARKit: metres, +Y up. The rear camera looks along -Z, the subject is at +Z.
iphone  device frame; pose_imu.jsonl stores T_world_from_iphone.
acam    A-Cam in OpenGL axes: +X right, +Y up, looks along -Z.
set     world turned 180 deg about Y, i.e. the axes of an A-Cam in its neutral pose.
        Light probes use it: +X camera right, +Y up, +Z towards the camera.
blender +X camera right, +Y away from the camera, +Z up.
All 4x4 matrices are row-major and map column vectors.
"""
import json
from pathlib import Path

import numpy as np

FLIP_Y = np.diag([-1.0, 1.0, -1.0, 1.0])  # 180 deg about Y: world<->set, iphone<->front camera
CV_GL = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenCV camera axes <-> OpenGL camera axes
BLENDER_FROM_WORLD = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
SET_FROM_BLENDER = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
SUBJECT_DISTANCE = 0.86  # A-Cam to face plane at the neutral pose
RIG_DROP = 0.082  # the phone sits this far above the A-Cam lens


def quat_matrix(quat):
    w, x, y, z = np.asarray(quat, float) / np.linalg.norm(quat)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rigid(rotation, position):
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = position
    return out


def load_take(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    lines = (root / manifest["files"]["pose_imu"]).read_text().splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    if len(rows) != manifest["frame_count"]:
        raise ValueError(f"{len(rows)} poses for {manifest['frame_count']} frames")
    return manifest, rows


def iphone_pose(row):
    return rigid(quat_matrix(row["quat"]), row["pos"])


def rig_transform(manifest):
    return np.array(manifest["rig_offset"]["T_acam_from_iphone"], float).reshape(4, 4)


def acam_pose(row, acam_from_iphone):
    return iphone_pose(row) @ np.linalg.inv(acam_from_iphone)


def camera_matrix(lens, width=None):
    scale = (width or lens["width"]) / lens["width"]
    return np.array([[lens["fx"] * scale, 0, lens["cx"] * scale],
                     [0, lens["fy"] * scale, lens["cy"] * scale], [0, 0, 1.0]])


def pixel_rays(lens, width=None, height=None):
    """Unnormalised OpenGL camera rays with z = -1, so point = ray * depth."""
    width, height = width or lens["width"], height or lens["height"]
    k = camera_matrix(lens, width)
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    return np.stack([(u - k[0, 2]) / k[0, 0], -(v - k[1, 2]) / k[1, 1], -np.ones_like(u)], -1)


def project(points, lens):
    """OpenGL camera-space points to (u, v, depth)."""
    depth = -points[..., 2]
    safe = np.maximum(depth, 1e-6)
    return (lens["fx"] * points[..., 0] / safe + lens["cx"],
            -lens["fy"] * points[..., 1] / safe + lens["cy"], depth)
