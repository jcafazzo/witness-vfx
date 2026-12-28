"""generate-sample: a synthetic take whose every stream derives from one rig motion and one room."""
import json
import wave
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.signal import butter, sosfilt
from scipy.spatial.transform import Rotation

from calibrate import PITCH_M, TAG_M, write_fixture
from geometry import BLENDER_FROM_WORLD, FLIP_Y, SUBJECT_DISTANCE, acam_pose, iphone_pose, rigid
from media import blender, blender_jobs, encode, scratch_dir, write_json
from probe import fit_probe
from subject import Subject

FPS, RATE = 30, 48000
MICS = dict(front=0.0, back=np.pi, left=-np.pi / 2, right=np.pi / 2)


def true_rig():
    """Phone above the A-Cam, toed down so its front camera frames the subject."""
    tilt = Rotation.from_euler("xyz", [-5.2, 0.6, 0.4], degrees=True).as_matrix()
    return rigid(tilt @ FLIP_Y[:3, :3], [0.006, 0.082, 0.012])


def rig_motion(count, acam_from_iphone):
    """T_world_from_iphone per frame. Only whole harmonics of the take, so it loops exactly."""
    phase = 2 * np.pi * np.arange(count) / count
    breath = np.sin(phase - 0.5)
    tremor = lambda a, b, c: np.sin(5 * phase + a) + 0.6 * np.sin(8 * phase + b) + 0.35 * np.sin(11 * phase + c)
    x = 0.072 * np.sin(phase) + 0.0005 * tremor(0.1, 1.2, 2.0)
    y = 0.007 * breath + 0.004 * np.cos(2 * phase) + 0.0005 * tremor(1.7, 0.4, 0.9)
    z = 0.016 * np.cos(2 * phase) + 0.0004 * tremor(2.6, 2.2, 0.2)
    position = np.stack([x, y, z], 1)  # set frame, A-Cam lens
    distance = SUBJECT_DISTANCE + z
    pitch = -np.arctan2(y * 0.9, distance) + np.radians(0.06) * tremor(0.8, 2.9, 1.1)
    yaw = np.arctan2(x * 0.93, distance) + np.radians(0.06) * tremor(2.1, 0.3, 2.4)
    roll = np.radians(0.7) * np.sin(phase + 0.9) + np.radians(0.05) * tremor(0.5, 1.5, 2.5)
    turns = Rotation.from_euler("YXZ", np.stack([yaw, pitch, roll], 1)).as_matrix()
    return np.stack([FLIP_Y @ rigid(turn, point) @ acam_from_iphone for turn, point in zip(turns, position)])


def ambisonic_take(count):
    """A voice walking around four cardioid capsules. Returns samples (n, 4) and azimuth (n,)."""
    rng = np.random.default_rng(66)
    length = count * RATE // FPS
    time = np.arange(length) / RATE
    phase = 2 * np.pi * time / (count / FPS)
    pitch = 118 + 16 * np.sin(2 * phase + 0.4) + 7 * np.sin(5 * phase)
    glottal = 2 * ((np.cumsum(pitch) / RATE) % 1.0) - 1
    voice = np.zeros(length)
    for low, high, gain in ((420, 760, 1.0), (1050, 1500, 0.55), (2300, 2900, 0.25)):
        voice += gain * sosfilt(butter(2, [low, high], "bandpass", fs=RATE, output="sos"), glottal)
    breath = sosfilt(butter(2, [2500, 7000], "bandpass", fs=RATE, output="sos"), rng.normal(size=length))
    syllables = np.clip(np.sin(phase * 4 + 0.6) + 0.35 * np.sin(phase * 7), 0, None) ** 0.7
    voice = voice / voice.std() * syllables + 0.12 * breath / breath.std() * (0.4 + syllables)
    azimuth = np.radians(18 + 52 * np.sin(phase))  # 0 = front, positive = right
    channels = [voice * (0.5 + 0.5 * np.cos(azimuth - angle)) for angle in MICS.values()]
    room = sosfilt(butter(1, 900, fs=RATE, output="sos"), rng.normal(size=(length, 4)), axis=0)
    audio = 0.13 * np.stack(channels, 1) + 0.012 * room / room.std()
    return np.clip(audio, -0.98, 0.98), azimuth


def write_wav24(path, audio):
    samples = np.round(audio * 8388607).astype("<i4")
    with wave.open(str(path), "wb") as output:
        output.setparams((audio.shape[1], 3, RATE, 0, "NONE", "not compressed"))
        output.writeframes(samples.reshape(-1, 1).view("u1")[:, :3].tobytes())


def timecode(index):
    seconds, frame = divmod(index, FPS)
    return f"{1 + seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}:{frame:02d}"


def telemetry(poses, audio, azimuth):
    """IMU readings are derivatives of the pose track, expressed in the device frame."""
    count = len(poses)
    positions, turns = poses[:, :3, 3], Rotation.from_matrix(poses[:, :3, :3])
    travelled, hop, rows = 0.0, RATE // FPS, []
    for index in range(count):
        before, after = (index - 1) % count, (index + 1) % count
        if index:
            travelled += float(np.linalg.norm(positions[index] - positions[index - 1]))
        acceleration = (positions[before] + positions[after] - 2 * positions[index]) * FPS**2
        gyro = (turns[before].inv() * turns[after]).as_rotvec() * FPS / 2
        # Specific force: an accelerometer at rest reads +1 g upwards.
        force = turns[index].inv().apply(acceleration / 9.80665 + [0, 1, 0])
        magnetic = turns[index].inv().apply([4.1, -51.8, -17.6])
        yaw, pitch, roll = turns[index].as_euler("YXZ", degrees=True)
        block = audio[index * hop:(index + 1) * hop]
        levels = 20 * np.log10(np.sqrt(np.mean(block**2, 0)) + 1e-6)
        angle = 2 * np.pi * index / count
        clean = lambda values, digits=6: np.round(values, digits).tolist()
        rows.append(dict(
            frame=index, t=round(index / FPS, 6), tc=timecode(index),
            pos=clean(positions[index]), quat=clean(np.roll(turns[index].as_quat(canonical=True), 1), 8),
            euler_deg=dict(roll=round(roll, 4), pitch=round(pitch, 4), yaw=round(yaw, 4)),
            gyro_rad_s=clean(gyro, 5), accel_g=clean(force, 5), mag_ut=clean(magnetic, 3),
            accel_mag_g=round(float(np.linalg.norm(force)), 5), dist_travelled_m=round(travelled, 5),
            audio_db=dict(zip(MICS, clean(levels, 2)), azimuth_deg=round(float(np.degrees(azimuth[index * hop + hop // 2])), 2),
                          energy=round(float(np.clip(1 + levels.max() / 50, 0, 1)), 4)),
            capture_bars=dict(shutter=0.55, iso=round(0.72 + 0.015 * np.sin(angle), 4), wb=round(0.48 + 0.008 * np.cos(angle), 4),
                              front=round(0.85 + 0.02 * np.sin(angle + 1), 4), rear=round(0.78 + 0.02 * np.cos(angle), 4)),
        ))
    return rows


def thermal(depth, near, far):
    """Warm = near, cool = far, black = no return."""
    level = np.clip((far - depth) / (far - near), 0, 1)
    image = cv.applyColorMap((level * 255).astype(np.uint8), cv.COLORMAP_TURBO)
    image[depth <= 0] = 0
    return image


def lens(fx, width=512, height=288):
    return dict(fx=round(fx, 4), fy=round(fx, 4), cx=width / 2, cy=height / 2, width=width, height=height,
                sensor_width_mm=36.0, focal_length_mm=round(fx * 36 / width, 3))


def generate(root, count):
    if count < 4:
        raise ValueError("--frames must be at least 4")
    root = Path(root).resolve()
    frames = root / "viewer_pack/frames"
    for folder in (frames, root / "truedepth", root / "lidar", root / "calibration", root / "composited", root / "ground_truth"):
        folder.mkdir(parents=True, exist_ok=True)
        for stale in folder.glob("*_[0-9]*.*"):
            stale.unlink()

    rig = true_rig()
    poses = rig_motion(count, rig)
    audio, azimuth = ambisonic_take(count)
    write_wav24(root / "audio_4ch.wav", audio)
    rows = telemetry(poses, audio, azimuth)
    (root / "pose_imu.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    poses = np.stack([iphone_pose(row) for row in rows])  # exactly what later stages will read
    lenses = dict(front=lens(640), rear=lens(341.3333), acam=lens(711.1111))

    print("building subject", flush=True)
    subject = Subject()
    surfaces = np.stack([subject.posed(2 * np.pi * index / count) for index in range(count)])
    to_blender = (BLENDER_FROM_WORLD @ FLIP_Y)[:3, :3].astype(np.float32)
    acam_poses = np.stack([acam_pose(row, rig) for row in rows])
    front_poses = poses @ FLIP_Y
    with scratch_dir() as scratch:
        texture = scratch / "subject.png"
        cv.imwrite(str(texture), np.round(np.dstack([subject.colour, subject.alpha]) * 255).astype(np.uint8))
        np.savez(scratch / "job.npz", lenses=json.dumps(lenses), vertices=surfaces @ to_blender.T, uv=subject.uv,
                 texture=str(texture), iphone=poses, rear=poses, front=front_poses, acam=acam_poses)
        parts = min(blender_jobs(), count)
        with ThreadPoolExecutor(parts) as pool:
            list(pool.map(lambda part: blender("blender_sample.py", scratch / "job.npz", frames, scratch, part, parts), range(parts)))
        scan = dict(np.load(scratch / "scan.npz"))
        ball = np.load(scratch / "probe_original.npz")
        onset = fit_probe(ball["normals"], ball["radiance"])

    print("simulating TrueDepth and LiDAR", flush=True)
    rng = np.random.default_rng(7)
    for index in range(count):
        front_from_set = np.linalg.inv(front_poses[index]) @ FLIP_Y
        depth, normal, cover = subject.splat(surfaces[index], front_from_set, lenses["front"])
        valid = cover > 0.55  # structured light drops out in wispy hair
        clean = depth * valid
        noisy = np.where(valid, depth + rng.normal(0, 0.0006, depth.shape), 0)
        cv.imwrite(str(root / f"truedepth/depth_{index:04d}.png"), np.round(noisy * 10000).astype(np.uint16))
        colour = np.where(valid[..., None], normal * 0.5 + 0.5, 0)[..., ::-1]
        cv.imwrite(str(root / f"truedepth/normal_{index:04d}.png"), np.round(colour * 65535).astype(np.uint16))
        cv.imwrite(str(frames / f"normal_{index:04d}.jpg"), np.round(colour * 255).astype(np.uint8), [cv.IMWRITE_JPEG_QUALITY, 96])
        _, _, truth = subject.splat(surfaces[index], np.linalg.inv(acam_poses[index]) @ FLIP_Y, lenses["acam"])
        cv.imwrite(str(root / f"ground_truth/alpha_{index:04d}.png"), np.round(truth * 255).astype(np.uint8))
        ranges = scan["lidar"][index]
        ranges = np.where(ranges > 0, ranges + rng.normal(0, 0.004, ranges.shape), 0)
        cv.imwrite(str(root / f"lidar/depth_{index:04d}.png"), np.round(ranges * 1000).astype(np.uint16))
        cv.imwrite(str(frames / f"lidar_{index:04d}.jpg"), cv.resize(thermal(ranges, 0.7, 4.0), (512, 288), interpolation=cv.INTER_LINEAR),
                   [cv.IMWRITE_JPEG_QUALITY, 95])
        if index == 0:
            face = face_cloud(clean, normal, lenses["front"], front_poses[0])
    write_json(root / "truedepth/face_cloud.json", face, compact=True)
    ranges = np.linalg.norm(scan["points"], axis=1)
    write_json(root / "lidar/room_cloud.json", dict(
        positions=np.round(scan["points"], 4).tolist(), depth_norm=np.round(np.clip(ranges / 4.5, 0, 1), 4).tolist(),
        colors=np.round(np.clip(scan["colours"], 0, 1) ** (1 / 2.2), 3).tolist()), compact=True)

    manifest = dict(
        schema_version="1.0", take_id=root.stem, slate="001_A_01", created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        device=dict(model="Synthetic iPhone Pro rig (generated sample)", ios_version="26.0", sensors=["TrueDepth", "LiDAR", "IMU", "Magnetometer", "4-ch microphone"]),
        capture=dict(resolution="512x288", fps=FPS, acam_fps=24, codec="H.264", color_space="sRGB", timecode_start="01:00:00:00",
                     bitrate_mbps=0.0, dropped_frames=0, lens_mm=50, aperture_f=4.0, shutter_denom=48, focus_m=SUBJECT_DISTANCE,
                     iso=800, wb_k=5200, zoom="1.0x", temp_c=36.4, disk_free_gb=128.0, battery_pct=86),
        duration_sec=round(count / FPS, 6), frame_count=count, intrinsics=lenses, truedepth_unit_m=0.0001, lidar_unit_m=0.001, tag_size_m=TAG_M, tag_pitch_m=PITCH_M,
        rig_offset=dict(T_acam_from_iphone=rigid(FLIP_Y[:3, :3], [0, 0.08, 0]).ravel().tolist(), calibration_method="nominal (uncalibrated)"),
        audio=dict(sample_rate_hz=RATE, bit_depth=24, channels=list(MICS), file="audio_4ch.wav"),
        scenes=[dict(id="original", label="Original Room", light_probe=onset)],
        files=dict(pose_imu="pose_imu.jsonl", truedepth_dir="truedepth", lidar_dir="lidar", front_rgb="front_rgb.mp4", rear_rgb="rear_rgb.mp4",
                   acam_raw="acam_raw.mp4", audio_4ch="audio_4ch.wav", composited_dir="composited", viewer_pack="viewer_pack/viewer_pack.json"))
    for prefix, key in (("front", "front_rgb"), ("rear", "rear_rgb"), ("acam_original", "acam_raw")):
        encode(frames / f"{prefix}_%04d.jpg", root / manifest["files"][key], FPS, count)
    size = (root / "acam_raw.mp4").stat().st_size
    manifest["capture"]["bitrate_mbps"] = round(size * 8 / manifest["duration_sec"] / 1e6, 2)
    write_fixture(root, rig, lenses, audio)
    write_json(root / "manifest.json", manifest)
    print(f"sample written: {root}  face {len(face['positions'])} pts, room {len(ranges)} pts")


def face_cloud(depth, normal, front, world_from_front, target=3600):
    """An even TrueDepth sampling of the first frame, in world space."""
    from geometry import pixel_rays
    mask = depth > 0
    stride = np.sqrt(mask.sum() / target)
    rows, columns = np.arange(0, depth.shape[0], stride).astype(int), np.arange(0, depth.shape[1], stride).astype(int)
    picked = np.zeros_like(mask)
    picked[np.ix_(rows, columns)] = True
    picked &= mask
    points = (pixel_rays(front) * depth[..., None])[picked]
    points = points @ world_from_front[:3, :3].T + world_from_front[:3, 3]
    normals = normal[picked] @ world_from_front[:3, :3].T
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    ranges = depth[picked]
    level = (ranges.max() - ranges) / np.ptp(ranges)  # 1 = nearest = hottest
    return dict(positions=np.round(points, 4).tolist(), normals=np.round(normals, 4).tolist(), depth_norm=np.round(level, 4).tolist())
