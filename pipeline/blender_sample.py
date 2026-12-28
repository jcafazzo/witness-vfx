"""Films the synthetic take: one studio, one subject, three cameras, one LiDAR.

blender --background --python blender_sample.py -- <job.npz> <frames dir> <scratch dir> <part> <parts>

Each part films every parts-th frame; part 0 also records the light probe and LiDAR.
"""
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from mathutils import Vector

from blender_common import *
from geometry import BLENDER_FROM_WORLD, pixel_rays

FLOOR, CEILING, LEFT, RIGHT, FRONT, BACK = -1.35, 1.5, -2.3, 2.3, 3.0, -3.1


def studio():
    rng = random.Random(66)
    wall = plain("wall", (0.30, 0.36, 0.37), 0.9, noise=0.06, scale=3, bump=0.1)
    plaster = plain("plaster", (0.55, 0.52, 0.47), 0.9, noise=0.05, scale=3)
    wood = plain("oak", (0.38, 0.21, 0.10), 0.5, noise=0.3, scale=5)
    black = plain("black", (0.025, 0.025, 0.028), 0.45)
    steel = plain("steel", (0.5, 0.5, 0.52), 0.35, 0.9)
    paper = plain("paper", (0.75, 0.72, 0.65), 0.8)
    height, middle = CEILING - FLOOR, (CEILING + FLOOR) / 2
    width, depth = RIGHT - LEFT, FRONT - BACK
    box("floor", (0, (FRONT + BACK) / 2, FLOOR - 0.05), (width, depth, 0.1), plain("concrete", (0.20, 0.185, 0.17), 0.55, noise=0.2, scale=2), bevel=0)
    box("ceiling", (0, (FRONT + BACK) / 2, CEILING + 0.05), (width, depth, 0.1), plain("ceiling", (0.35, 0.35, 0.35), 0.9), bevel=0)
    box("front-wall", (0, FRONT + 0.05, middle), (width, 0.1, height), wall, bevel=0)
    box("rear-wall", (0, BACK - 0.05, middle), (width, 0.1, height), plaster, bevel=0)
    box("left-wall", (LEFT - 0.05, (FRONT + BACK) / 2, middle), (0.1, depth, height), wall, bevel=0)
    box("right-wall", (RIGHT + 0.05, (FRONT + BACK) / 2, middle), (0.1, depth, height), plaster, bevel=0)

    # Seen by the A-Cam, behind the subject.
    colours = [(0.36, 0.08, 0.05), (0.07, 0.15, 0.24), (0.55, 0.38, 0.12), (0.10, 0.20, 0.13), (0.62, 0.57, 0.47), (0.16, 0.10, 0.16)]
    spines = [plain(f"spine{index}", colour, 0.7) for index, colour in enumerate(colours)]

    def shelf(x, y, z, span, facing):
        box("shelf", (x, y, z), (span, 0.27, 0.03), wood)
        cursor = x - span / 2 + 0.05
        while cursor < x + span / 2 - 0.08:
            if rng.random() < 0.2:
                cursor += rng.uniform(0.05, 0.13)
                continue
            thick, tall = rng.uniform(0.018, 0.045), rng.uniform(0.17, 0.27)
            box("book", (cursor + thick / 2, y - 0.02 * facing, z + 0.015 + tall / 2), (thick, 0.18, tall), rng.choice(spines), bevel=0.002)
            cursor += thick + 0.002

    for level in (-0.62, -0.18, 0.26, 0.70):
        shelf(-1.05, 2.82, level, 1.15, 1)
    for x in (-1.65, -0.46):
        box("upright", (x, 2.82, 0.0), (0.03, 0.27, 1.9), wood)
    box("print", (0.62, 2.97, 0.34), (0.52, 0.03, 0.7), black)
    box("print-mat", (0.62, 2.95, 0.34), (0.47, 0.012, 0.65), paper)
    box("print-art", (0.62, 2.942, 0.38), (0.30, 0.008, 0.38), plain("art", (0.55, 0.20, 0.08), 0.8, noise=0.9, scale=6))
    box("sideboard", (0.95, 2.74, -0.86), (1.2, 0.42, 0.9), wood)
    cylinder("lamp-stem", (1.22, 2.7, -0.22), 0.012, 0.4, steel)
    lathe("lamp-shade", [(0.16, 0), (0.11, 0.24)], (1.22, 2.7, -0.07), glow("shade", (1.0, 0.55, 0.22), 5))
    leaf = plain("leaf", (0.06, 0.20, 0.06), 0.5)
    cylinder("pot", (0.62, 2.7, -0.33), 0.07, 0.15, paper)
    for index in range(16):
        angle, lift = index * 2.4, 0.12 + 0.016 * index
        box("leaf", (0.62 + 0.09 * math.cos(angle), 2.7 + 0.09 * math.sin(angle), -0.25 + lift), (0.17, 0.05, 0.004), leaf, (0.2, -0.75, angle), 0)

    # Behind the rig, seen by the rear camera and LiDAR.
    for x in (-1.75, -0.35):
        for y in (-2.72, -3.0):
            box("rack-post", (x, y, -0.25), (0.03, 0.03, 2.2), steel, bevel=0)
    cases = [plain("case", (0.05, 0.05, 0.055), 0.5), plain("bin", (0.55, 0.25, 0.05), 0.6), plain("crate", (0.10, 0.22, 0.34), 0.6), paper]
    for level in (-1.05, -0.5, 0.05, 0.6):
        box("rack-shelf", (-1.05, -2.86, level), (1.45, 0.34, 0.025), steel)
        cursor = -1.68
        while cursor < -0.62:
            span, tall = rng.uniform(0.18, 0.38), rng.uniform(0.15, 0.4)
            box("kit", (cursor + span / 2, -2.85, level + 0.013 + tall / 2), (span, 0.27, tall), rng.choice(cases), bevel=0.012)
            cursor += span + rng.uniform(0.02, 0.09)
    box("desk", (0.95, -2.55, -0.62), (1.5, 0.7, 0.04), wood)
    for x in (0.25, 1.65):
        for y in (-2.25, -2.85):
            box("desk-leg", (x, y, -0.99), (0.05, 0.05, 0.71), black)
    screen = glow("screen", (0.25, 0.45, 0.75), 1.4)
    for x, turn in ((0.65, 0.12), (1.32, -0.12)):
        box("monitor", (x, -2.72, -0.22), (0.62, 0.03, 0.37), black, (0, 0, turn))
        box("display", (x, -2.698, -0.22), (0.58, 0.012, 0.33), screen, (0, 0, turn))
        box("monitor-foot", (x, -2.72, -0.5), (0.05, 0.05, 0.2), black)
    box("keyboard", (0.95, -2.36, -0.59), (0.42, 0.14, 0.02), black)
    box("chair-seat", (0.75, -1.85, -0.87), (0.46, 0.46, 0.07), black, bevel=0.02)
    box("chair-back", (0.75, -1.62, -0.52), (0.44, 0.06, 0.55), black, bevel=0.02)
    cylinder("chair-post", (0.75, -1.85, -1.1), 0.03, 0.42, steel)
    cylinder("chair-base", (0.75, -1.85, -1.31), 0.26, 0.04, black)
    for index in range(4):
        box("acoustic", (-0.02 + 0.52 * index, -3.06, 0.78), (0.48, 0.05, 0.48), plain(f"foam{index}", (0.12, 0.13, 0.15), 1.0), bevel=0.01)

    # The key is a real softbox on a stand, so it lights the subject and shows up in the scan.
    face = Vector((0, SUBJECT_DISTANCE, 0))
    key = Vector((-1.15, -0.95, 0.72))
    panel("softbox-face", key, face, (0.72, 0.95), glow("softbox", (1.0, 0.93, 0.84), 15))
    shell = lathe("softbox-shell", [(0.66, 0), (0.16, 0.42), (0.0, 0.42)], (0, 0, 0), black, segments=4)
    shell.matrix_world = aim(key, face) @ place((0, 0, 0.012), (0, 0, math.pi / 4))
    base = key + (key - face).normalized() * 0.42
    rod("stand", (base.x, base.y, FLOOR), base, 0.016, black)
    for index in range(3):
        angle = index * 2.094
        rod("stand-leg", (base.x, base.y, FLOOR + 0.4), (base.x + 0.42 * math.cos(angle), base.y + 0.42 * math.sin(angle), FLOOR + 0.01), 0.011, black)
    panel("bounce", (1.9, -0.2, 0.35), face, (1.0, 1.4), glow("bounce", (0.75, 0.86, 1.0), 1.3))
    panel("hair-light", (1.35, 2.3, 1.42), face, (0.4, 0.4), glow("hair", (1.0, 0.9, 0.78), 11))
    panel("wash", (-0.6, 1.9, 1.46), (-0.3, 3.0, 0.1), (1.2, 0.25), glow("wash", (1.0, 0.85, 0.68), 7))
    panel("work-light", (0.3, -2.0, 1.46), (0.3, -2.4, -0.6), (1.6, 0.3), glow("work", (0.9, 0.95, 1.0), 6))


def subject_material(texture):
    material = bpy.data.materials.new("subject")
    graph = Graph(material)
    image = graph("TexImage")
    image.image = bpy.data.images.load(texture)
    image.image.alpha_mode = "CHANNEL_PACKED"
    dimmed = graph.mix(1.0, image.outputs["Color"], (0.82, 0.82, 0.82), "MULTIPLY")
    skin = graph("BsdfPrincipled", Base_Color=dimmed, Roughness=0.52, Specular_IOR_Level=0.3)
    graph.output(graph("MixShader", Fac=image.outputs["Alpha"], i1=graph("BsdfTransparent"), i2=skin))
    return material


def scan(camera_pose, rays, depsgraph):
    """Ray-cast real geometry; returns range along the optical axis, colour and world normal."""
    scene = bpy.context.scene
    matrix = BLENDER_FROM_WORLD @ camera_pose
    origin = Vector(matrix[:3, 3])
    directions = rays.reshape(-1, 3) @ matrix[:3, :3].T
    lengths = np.linalg.norm(directions, axis=1)
    depth = np.zeros(len(directions), np.float32)
    colour = np.zeros((len(directions), 3), np.float32)
    for index, direction in enumerate((directions / lengths[:, None]).tolist()):
        hit, point, _, _, thing, _ = scene.ray_cast(depsgraph, origin, direction)
        if hit:
            depth[index] = (point - origin).length / lengths[index]
            colour[index] = thing.data.materials[0].diffuse_color[:3]
    return depth, colour


def main():
    job_path, frames, scratch, part, parts = sys.argv[sys.argv.index("--") + 1:]
    part, parts = int(part), int(parts)
    job = np.load(job_path)
    lenses = json.loads(str(job["lenses"]))
    scene = reset(lenses["acam"]["width"], lenses["acam"]["height"], 24, "AgX - Base Contrast", 0.35)
    graph = Graph(scene.world)
    graph.output(graph("Background", Color=(0.02, 0.022, 0.025), Strength=1), "World")
    studio()
    if part == 0:
        measure(job, lenses, scratch)
    film(job, lenses, frames, range(part, len(job["vertices"]), parts))


def measure(job, lenses, scratch):
    normals, values = probe(scratch)
    np.savez(f"{scratch}/probe_original.npz", normals=normals, radiance=values)
    # LiDAR first: the subject is not in its half of the room and need not be in the BVH.
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    rays = pixel_rays(lenses["rear"], 256, 144)
    started = time.time()
    lidar = np.stack([scan(pose, rays, depsgraph)[0].reshape(144, 256) for pose in job["iphone"]])
    # The room cloud accumulates a sweep of the whole rear hemisphere, softbox included.
    count = 8500
    order = np.arange(count) + 0.5
    lift = np.sin(np.radians(-62) + (np.radians(62) * 2) * order / count)
    turn = np.pi * ((order * 0.61803398875) % 1.0) - np.pi / 2
    level = np.sqrt(1 - lift**2)
    sweep = np.stack([level * np.sin(turn), lift, -level * np.cos(turn)], -1)
    depth, colour = scan(np.eye(4), sweep, depsgraph)
    np.savez(f"{scratch}/scan.npz", lidar=lidar, points=(sweep * depth[:, None])[depth > 0], colours=colour[depth > 0])
    print(f"lidar {time.time() - started:.1f}s", flush=True)


def film(job, lenses, frames, indices):
    scene, vertices = bpy.context.scene, job["vertices"]
    surface = grid_mesh("subject", vertices[0], subject_material(str(job["texture"])), job["uv"])
    cameras = {name: add_camera(name, lenses[name], 4.0 if name == "acam" else None) for name in lenses}
    prefix = dict(front="front", rear="rear", acam="acam_original")
    started = time.time()
    for order, index in enumerate(indices):
        surface.data.vertices.foreach_set("co", vertices[index].ravel())
        surface.data.update()
        for name, camera in cameras.items():
            set_pose(camera, job[name][index])
            scene.camera = camera
            render(f"{frames}/{prefix[name]}_{index:04d}.jpg", 97)
        progress("sample", order, len(indices), started)


main()
