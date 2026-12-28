"""Rig-offset and sync calibration.

calibration/front_NN.png + acam_NN.png are simultaneous views of a 2x2 AprilTag 36h11 board
(ids 0-3) from the phone's front camera and the A-Cam; calibration/acam.wav is the A-Cam's
scratch track. Real captures can replace the synthetic ones file for file.

A manifest with tag_size_m but no tag_pitch_m means a lone tag, ID 0, as WitnessCapture's
calibration screen shows it; a single unnumbered front.png + acam.png pair is accepted too.
"""
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.io import wavfile
from scipy.signal import correlate, correlation_lags
from scipy.spatial.transform import Rotation

from geometry import CV_GL, FLIP_Y, camera_matrix, load_take, rigid
from media import write_json

TAG_M, PITCH_M = 0.08, 0.10
SCRATCH_DELAY = 1187  # samples the synthetic A-Cam track lags by


def dictionary():
    return cv.aruco.getPredefinedDictionary(cv.aruco.DICT_APRILTAG_36h11)


def board_points(tag, size=TAG_M, pitch=PITCH_M):
    """Corners of one tag in metres, in detector order, board plane z = 0 (OpenCV y down)."""
    centre = np.array([(tag % 2 - 0.5) * pitch, (tag // 2 - 0.5) * pitch, 0])
    return centre + np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * size / 2


def write_fixture(root, rig, lenses, audio):
    """Photograph the board through both lenses with the sample's true rig offset."""
    folder, density = root / "calibration", 4000  # board pixels per metre
    size = int(0.22 * density)
    board = np.full((size, size), 235, np.uint8)
    for tag in range(4):
        side = int(TAG_M * density)
        corner = np.round((board_points(tag)[0, :2] + 0.11) * density).astype(int)
        board[corner[1]:corner[1] + side, corner[0]:corner[0] + side] = np.clip(cv.aruco.generateImageMarker(dictionary(), tag, side), 18, 235)
    board_from_pixel = np.array([[1 / density, 0, -0.11], [0, 1 / density, -0.11], [0, 0, 1]])
    front_from_acam = CV_GL @ FLIP_Y @ np.linalg.inv(rig) @ CV_GL
    rng = np.random.default_rng(3)
    views = [(0, 0, 0, 0, 0, 0.80), (28, 0, 5, -0.05, 0.02, 0.86), (-25, 12, -8, 0.05, -0.02, 0.78), (5, 32, 12, 0.03, 0.03, 0.92), (-8, -30, 3, -0.04, -0.03, 0.72), (18, -20, -15, 0.0, 0.04, 0.66)]
    for index, (rx, ry, rz, *position) in enumerate(views):
        acam_from_board = rigid(Rotation.from_euler("xyz", [rx, ry, rz], degrees=True).as_matrix(), position)
        for name, pose in (("acam", acam_from_board), ("front", front_from_acam @ acam_from_board)):
            matrix = camera_matrix(lenses[name], 2560) @ pose[:3][:, [0, 1, 3]] @ board_from_pixel
            image = cv.warpPerspective(board, matrix, (2560, 1440), flags=cv.INTER_LINEAR, borderValue=70)
            image = cv.resize(image, (1280, 720), interpolation=cv.INTER_AREA).astype(np.float32)
            image = cv.GaussianBlur(image, (0, 0), 0.6) + rng.normal(0, 1.5, image.shape)
            cv.imwrite(str(folder / f"{name}_{index:02d}.png"), np.clip(image, 0, 255).astype(np.uint8))
    mono = audio.mean(1) * 0.7
    scratch = np.concatenate([np.zeros(SCRATCH_DELAY), mono])[:len(mono)] + rng.normal(0, 0.004, len(mono))
    wavfile.write(folder / "acam.wav", 48000, scratch.astype(np.float32))
    write_json(root / "ground_truth/calibration.json", dict(T_acam_from_iphone=rig.ravel().tolist(), acam_delay_samples=SCRATCH_DELAY))


def detect(path):
    image = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    settings = cv.aruco.DetectorParameters()
    settings.cornerRefinementMethod = cv.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv.aruco.ArucoDetector(dictionary(), settings).detectMarkers(image)
    found = {} if ids is None else {int(tag): corner.reshape(4, 2).astype(float) for tag, corner in zip(ids.ravel(), corners) if tag < 4}
    return found, image.shape[1]


def board_pose(found, tags, matrix, size, pitch):
    points = np.concatenate([board_points(tag, size, pitch) for tag in tags])
    pixels = np.concatenate([found[tag] for tag in tags])
    solved, rotation, translation = cv.solvePnP(points, pixels, matrix, None, flags=cv.SOLVEPNP_IPPE)
    if not solved:
        raise ValueError("solvePnP failed")
    rotation, translation = cv.solvePnPRefineLM(points, pixels, matrix, None, rotation, translation)
    return points @ cv.Rodrigues(rotation)[0].T + translation.ravel(), pixels


def kabsch(source, target):
    """Rigid transform that best maps source points onto target points."""
    a, b = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b))
    rotation = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return rigid(rotation, b - rotation @ a)


def solve_rig(folder, lenses, size=TAG_M, pitch=PITCH_M):
    front_points, acam_points, acam_pixels, views = [], [], [], 0
    for path in sorted(folder.glob("front*.png")):
        front, front_width = detect(path)
        acam, acam_width = detect(path.with_name(path.name.replace("front", "acam")))
        shared = sorted(front.keys() & acam.keys() & (set(range(4)) if pitch else {0}))
        if not shared:
            print(f"  {path.name}: no shared tags, skipped")
            continue
        acam_matrix = camera_matrix(lenses["acam"], acam_width)
        front_points.append(board_pose(front, shared, camera_matrix(lenses["front"], front_width), size, pitch)[0])
        points, pixels = board_pose(acam, shared, acam_matrix, size, pitch)
        acam_points.append(points)
        acam_pixels.append(pixels * lenses["acam"]["width"] / acam_width)
        views += 1
    if not views:
        raise ValueError(f"No AprilTag 36h11 board (ids 0-3) seen by both cameras in {folder}")
    source, target, pixels = map(np.concatenate, (front_points, acam_points, acam_pixels))
    acam_from_front = kabsch(source, target)
    moved = source @ acam_from_front[:3, :3].T + acam_from_front[:3, 3]
    image = moved @ camera_matrix(lenses["acam"]).T
    error = np.sqrt(np.mean(np.sum((image[:, :2] / image[:, 2:] - pixels) ** 2, 1)))
    return CV_GL @ acam_from_front @ CV_GL @ FLIP_Y, float(error), views, len(source)


def mono(path):
    rate, samples = wavfile.read(path)
    samples = samples.astype(float)
    return rate, samples if samples.ndim == 1 else samples.mean(1)


def solve_sync(reference_path, scratch_path):
    rate, reference = mono(reference_path)
    other_rate, scratch = mono(scratch_path)
    if rate != other_rate:
        raise ValueError(f"Sync audio rates differ: {rate} vs {other_rate}")
    reference, scratch = reference - reference.mean(), scratch - scratch.mean()
    score = correlate(scratch, reference, mode="full", method="fft")
    peak = int(np.argmax(score))
    confidence = float(score[peak] / (np.linalg.norm(reference) * np.linalg.norm(scratch)))
    return int(correlation_lags(len(scratch), len(reference))[peak]), rate, confidence


def calibrate(root):
    root = Path(root).resolve()
    manifest, _ = load_take(root)
    size = manifest.get("tag_size_m", TAG_M)
    pitch = manifest.get("tag_pitch_m", 0 if "tag_size_m" in manifest else PITCH_M)
    transform, error, views, corners = solve_rig(root / "calibration", manifest["intrinsics"], size, pitch)
    manifest["rig_offset"] = dict(T_acam_from_iphone=np.round(transform, 9).ravel().tolist(),
                                  calibration_method=f"AprilTag 36h11 board, solvePnP + Kabsch over {views} views / {corners} corners",
                                  reprojection_error_px=round(error, 4))
    delay, rate, confidence = solve_sync(root / manifest["files"]["audio_4ch"], root / "calibration/acam.wav")
    manifest["audio"].update(acam_delay_samples=delay, acam_delay_sec=round(delay / rate, 7),
                             acam_delay_frames=round(delay / rate * manifest["capture"]["fps"], 4),
                             sync_method="scipy.signal.correlate", sync_confidence=round(confidence, 4))
    write_json(root / "manifest.json", manifest)
    print(f"rig: {views} views, reprojection {error:.3f} px; A-Cam audio lags {delay} samples ({delay / rate * 1000:.2f} ms, r={confidence:.2f})")
    truth_path = root / "ground_truth/calibration.json"
    if truth_path.exists():
        import json
        truth = json.loads(truth_path.read_text())
        delta = np.linalg.inv(np.reshape(truth["T_acam_from_iphone"], (4, 4))) @ transform
        angle = np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude())
        print(f"  vs ground truth: {np.linalg.norm(delta[:3, 3]) * 1000:.2f} mm, {angle:.3f} deg, {delay - truth['acam_delay_samples']:+d} samples")
