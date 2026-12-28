"""Relight the subject with each set's probe, composite it and write the viewer pack."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from geometry import FLIP_Y, acam_pose, load_take, pixel_rays, rig_transform
from media import encode, write_json
from roto import local_colour
from truedepth import register, spread_normals

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
FRAME_KEYS = ("frame", "t", "tc", "pos", "quat", "euler_deg", "gyro_rad_s", "accel_g", "mag_ut", "accel_mag_g", "dist_travelled_m", "audio_db", "capture_bars")
NEUTRAL = dict(key_dir=[0, 0.3, 0.95], key_rgb=[0.7] * 3, fill_dir=[0, 0, 1], fill_rgb=[0.2] * 3, rim_dir=[0, 1, 0], rim_rgb=[0] * 3, ambient_rgb=[0.2] * 3)


def to_linear(image):
    return np.where(image <= 0.04045, image / 12.92, ((image + 0.055) / 1.055) ** 2.4).astype(np.float32)


def to_display(image):
    image = np.clip(image, 0, 1)
    return np.where(image <= 0.0031308, image * 12.92, 1.055 * image ** (1 / 2.4) - 0.055).astype(np.float32)


def shade(normals, view, light):
    """Lambertian irradiance and Fresnel rim specular for set-frame normals and view vectors."""
    def lobe(name, wrap):
        direction = np.array(light[f"{name}_dir"], np.float32)
        facing = np.clip((normals @ direction + wrap) / (1 + wrap), 0, None)
        return facing[..., None] * np.array(light[f"{name}_rgb"], np.float32)

    sky = 0.75 + 0.25 * normals[..., 1:2]  # the ground side sees less ambient
    diffuse = lobe("key", 0.05) + lobe("fill", 0.2) + lobe("rim", 0.0) + sky * np.array(light["ambient_rgb"], np.float32)
    grazing = 1 - np.clip((normals * view).sum(-1), 0, 1)
    fresnel = 0.04 + 0.96 * grazing**4
    return diffuse, fresnel[..., None] * lobe("rim", 0.35)


def relight(subject, alpha, normals, view, onset, light, background):
    """Ratio-image relighting: divide out the on-set shading, multiply in the new one."""
    old, _ = shade(normals, view, onset)
    new, rim = shade(normals, view, light)
    solid = alpha > 0.9
    # Keep the sets' real exposure differences, but pull the talent most of the way to mid.
    level = float((new @ LUMA)[solid].mean() / (old @ LUMA)[solid].mean())
    gain = (0.92 / level) ** 0.75
    # A colourist would part-balance strongly coloured light rather than let skin clip.
    grey = (new @ LUMA)[..., None]
    new = grey + (new - grey) * 0.80
    floor = 0.05 * float((old @ LUMA)[solid].mean())
    ratio = gain * (new + floor * 0.5) / (old + floor)
    ratio = cv.GaussianBlur(np.clip(ratio, 0.04, 3.2).astype(np.float32), (0, 0), 0.8)
    lit = subject * ratio + 0.5 * gain * rim * alpha[..., None]
    # Grade towards the plate: a touch of its cast in the shadows and its overall contrast.
    plate = background.reshape(-1, 3)
    cast = plate.mean(0) / max(float(plate.mean(0) @ LUMA), 1e-4)
    shadow = np.exp(-(lit @ LUMA)[..., None] / 0.10)
    lit = lit * (1 + 0.22 * shadow * (cast - 1)) + 0.05 * np.percentile(plate, 8, axis=0) * shadow
    knee = 0.62
    peak = lit.max(2, keepdims=True)
    rolled = knee + (1 - knee) * (1 - np.exp(-(peak - knee) / (1 - knee)))
    return np.where(peak > knee, lit * rolled / np.maximum(peak, 1e-6), lit).astype(np.float32)


def composite(lit, alpha, background, index):
    edge = alpha[..., None]
    # Light wrap: bright plate bleeds a little over the silhouette, as in a real lens.
    glow = cv.GaussianBlur(background * (1 - edge), (0, 0), 5)
    outside = cv.GaussianBlur(1 - alpha, (0, 0), 3)[..., None]
    comp = lit * edge + background * (1 - edge) + 0.22 * glow * outside * edge
    grain = np.random.default_rng(900 + index).normal(0, 0.0045, alpha.shape).astype(np.float32)
    return np.clip(to_display(comp) + cv.GaussianBlur(grain, (0, 0), 0.5)[..., None], 0, 1)


def load(path):
    image = cv.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return image[..., ::-1].astype(np.float32) / 255


def relight_composite(root):
    root = Path(root).resolve()
    manifest, rows = load_take(root)
    rig, count, fps = rig_transform(manifest), manifest["frame_count"], manifest["capture"]["fps"]
    frames, composited = root / "viewer_pack/frames", root / manifest["files"].get("composited_dir", "composited")
    composited.mkdir(parents=True, exist_ok=True)
    entries = {scene["id"]: scene for scene in manifest.get("scenes", [])}
    sets = [scene for scene in entries.values() if scene.get("bg_prefix")]
    if not sets:
        raise ValueError("No rendered scenes in manifest.json; run render-bg first")
    onset = entries.get("original", {}).get("light_probe", NEUTRAL)
    rays = pixel_rays(manifest["intrinsics"]["acam"])
    rays /= np.linalg.norm(rays, axis=2, keepdims=True)

    def one(index):
        image = to_linear(load(frames / f"acam_original_{index:04d}.jpg"))
        alpha = cv.imread(str(composited / f"matte_{index:04d}.png"), cv.IMREAD_UNCHANGED)
        if alpha is None:
            raise FileNotFoundError(f"matte_{index:04d}.png; run roto first")
        alpha = alpha.astype(np.float32) / 65535
        depth, normals = register(root, manifest, index, rig)
        normals = cv.GaussianBlur(spread_normals(normals, depth), (0, 0), 1.0)
        turn = (FLIP_Y @ acam_pose(rows[index], rig))[:3, :3]
        normals = normals @ turn.T
        normals = (normals / np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-6)).astype(np.float32)
        view = (-rays @ turn.T).astype(np.float32)
        # Remove the old room's colour from soft edges before moving them to a new one.
        room = local_colour(image, (alpha < 0.02).astype(np.float32), 5)
        inner = local_colour(image, (alpha > 0.98).astype(np.float32), 3)
        edge = alpha[..., None]
        clean = np.clip((image - (1 - edge) * room) / np.maximum(edge, 0.25), 0, 1)
        sure = np.clip((edge - 0.25) / 0.6, 0, 1)
        subject = np.where(edge > 0.98, image, clean * sure + np.minimum(inner, 1) * (1 - sure)).astype(np.float32)
        for scene in sets:
            background = to_linear(load(frames / f"{scene['bg_prefix']}{index:04d}.jpg"))
            lit = relight(subject, alpha, normals, view, onset, scene["light_probe"], background)
            picture = composite(lit, alpha, background, index)
            cv.imwrite(str(frames / f"{scene['composite_prefix']}{index:04d}.jpg"), np.round(picture[..., ::-1] * 255).astype(np.uint8), [cv.IMWRITE_JPEG_QUALITY, 95])

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, range(count)))
    for scene in sets:
        encode(frames / f"{scene['composite_prefix']}%04d.jpg", composited / f"comp_{scene['id']}.mp4", fps, count)
    encode(frames / "matte_%04d.jpg", composited / "matte.mp4", fps, count)
    write_pack(root, manifest, rows, sets, frames)
    print(f"composited {len(sets)} scenes x {count} frames")


def write_pack(root, manifest, rows, sets, frames):
    names = dict(front="front", rear="rear", original="acam_original")
    for scene in sets:
        names[f"{scene['id']}_bg"], names[scene["id"]] = scene["bg_prefix"][:-1], scene["composite_prefix"][:-1]
    names.update(matte="matte", normal="normal", lidar_depth="lidar")
    packed = []
    for index, row in enumerate(rows):
        images = {key: f"frames/{prefix}_{index:04d}.jpg" for key, prefix in names.items()}
        for path in images.values():
            if not (frames.parent / path).is_file():
                raise FileNotFoundError(frames.parent / path)
        packed.append({key: row[key] for key in FRAME_KEYS} | dict(images=images))
    pack = dict(
        take_id=manifest["take_id"], slate=manifest["slate"], fps=manifest["capture"]["fps"], frame_count=len(rows), capture=manifest["capture"],
        scenes=[dict(id="original", label="Original Room"), *(dict(id=scene["id"], label=scene["label"], light_probe=scene["light_probe"]) for scene in sets), dict(id="matte", label="Alpha Matte")],
        face_cloud=json.loads((root / manifest["files"]["truedepth_dir"] / "face_cloud.json").read_text()),
        room_cloud=json.loads((root / manifest["files"]["lidar_dir"] / "room_cloud.json").read_text()), frames=packed)
    write_json(root / manifest["files"].get("viewer_pack", "viewer_pack/viewer_pack.json"), pack, compact=True)
