"""render-bg: run the Blender sets with this take's camera and record their light probes."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from geometry import acam_pose, load_take, rig_transform
from media import blender, blender_jobs, scratch_dir, write_json
from probe import fit_probe

LABELS = dict(workshop="Wooden Workshop", canyon="Desert Canyon", nebula="Space Nebula")


def render_backgrounds(root, scenes, samples):
    root = Path(root).resolve()
    scenes = [scene.strip() for scene in scenes if scene.strip()]
    unknown = set(scenes) - LABELS.keys()
    if unknown or not scenes:
        raise ValueError(f"Unknown scenes {sorted(unknown)}; choose from {list(LABELS)}")
    manifest, rows = load_take(root)
    rig = rig_transform(manifest)
    frames = root / "viewer_pack/frames"
    frames.mkdir(parents=True, exist_ok=True)
    job = dict(lens=manifest["intrinsics"]["acam"], samples=samples, frames=list(range(len(rows))), poses=[acam_pose(row, rig).tolist() for row in rows])

    def film(scene):
        with scratch_dir() as scratch:
            (scratch / "job.json").write_text(json.dumps(job | dict(scenes=[scene])))
            blender("blender_render_bg.py", scratch / "job.json", frames, scratch)
            ball = np.load(scratch / f"probe_{scene}.npz")
            return fit_probe(ball["normals"], ball["radiance"])

    # One Blender per set: scene sync and denoising overlap while the GPU stays busy.
    with ThreadPoolExecutor(blender_jobs()) as pool:
        probes = dict(zip(scenes, pool.map(film, scenes)))
    entries = {scene["id"]: scene for scene in manifest.get("scenes", [])}
    entries.setdefault("original", dict(id="original", label="Original Room"))
    for scene, light in probes.items():
        entries[scene] = dict(id=scene, label=LABELS[scene], bg_prefix=f"bg_{scene}_", composite_prefix=f"comp_{scene}_", light_probe=light)
    order = ["original", *LABELS]
    manifest["scenes"] = sorted(entries.values(), key=lambda scene: order.index(scene["id"]) if scene["id"] in order else len(order))
    manifest["light_probe_frame"] = "neutral A-Cam axes: +X camera right, +Y up, +Z towards camera; directions point at the light"
    write_json(root / "manifest.json", manifest)
