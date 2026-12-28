"""Virtual sets for render-bg, filmed with the take's own A-Cam poses and intrinsics.

blender --background --python blender_render_bg.py -- <job.json> <frames dir> <scratch dir>

Sets are metric and built around the neutral A-Cam at the origin (+X right, +Y away, +Z up),
so a background parallaxes exactly as the real room did.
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

FACE = (0, SUBJECT_DISTANCE, 0)


def world(colour, strength=1.0):
    graph = Graph(bpy.context.scene.world)
    graph.output(graph("Background", Color=colour, Strength=strength), "World")


def timber(name, dark, light, stretch=(1, 14, 14), roughness=0.55):
    material = bpy.data.materials.new(name)
    graph = Graph(material)
    info = graph("ObjectInfo")
    shifted = graph("VectorMath", i0=graph("TexCoord").outputs["Object"], i1=graph.math("MULTIPLY", info.outputs["Random"], 9.0))
    stretched = graph("Mapping", Vector=shifted, Scale=stretch)
    grain = graph("TexNoise", Vector=stretched, Scale=2.2, Detail=8.0, Roughness=0.65, Distortion=0.8)
    colour = graph.ramp(grain, (0.28, dark), (0.72, light))
    tint = graph.math("ADD", graph.math("MULTIPLY", info.outputs["Random"], 0.5), 0.7)
    varied = graph("HueSaturation", Value=tint, Color=colour)
    bump = graph("Bump", Strength=0.35, Distance=0.006, Height=grain)
    graph.output(graph("BsdfPrincipled", Base_Color=varied, Roughness=roughness, Normal=bump))
    material.diffuse_color = (*light, 1)
    return material


def workshop():
    """Wooden Workshop: pegboard, bench, beams and tungsten pendants."""
    rng = random.Random(4)
    scene = bpy.context.scene
    scene.view_settings.exposure = 0.7
    world((0.05, 0.045, 0.045))
    plank = timber("plank", (0.045, 0.02, 0.009), (0.22, 0.105, 0.045))
    beam = timber("beam", (0.07, 0.032, 0.013), (0.33, 0.17, 0.075))
    post = timber("post", (0.07, 0.032, 0.013), (0.33, 0.17, 0.075), (14, 14, 1))
    bench = timber("bench", (0.16, 0.075, 0.03), (0.50, 0.28, 0.13), roughness=0.4)
    handle = timber("handle", (0.20, 0.07, 0.02), (0.55, 0.27, 0.10), (6, 6, 1), 0.35)
    steel = plain("steel", (0.55, 0.54, 0.52), 0.28, 1.0, noise=0.2, scale=12)
    iron = plain("iron", (0.05, 0.05, 0.052), 0.45, 0.8)
    brass = plain("brass", (0.75, 0.48, 0.16), 0.25, 1.0)
    red, blue, green = plain("red", (0.42, 0.035, 0.02), 0.4), plain("blue", (0.03, 0.10, 0.22), 0.4), plain("green", (0.04, 0.13, 0.07), 0.45)
    wall = 3.4
    for index in range(16):
        box("plank", (0, wall + 0.04, -1.3 + 0.17 * index), (4.6, 0.04, 0.164), plank)
    box("floor", (0, 1.0, -1.4), (6, 6, 0.1), plank, bevel=0)
    box("ceiling", (0, 1.0, 1.5), (6, 6, 0.1), plank, bevel=0)

    board = bpy.data.materials.new("pegboard")
    graph = Graph(board)
    spread = graph("SeparateXYZ", Vector=graph("TexCoord").outputs["Object"])
    square = [graph.math("POWER", graph.math("SUBTRACT", graph.math("FRACT", graph.math("DIVIDE", spread.outputs[axis], 0.04)), 0.5), 2.0) for axis in ("X", "Z")]
    hole = graph.math("LESS_THAN", graph.math("ADD", *square), 0.022)
    tone = graph.ramp(graph("TexNoise", Scale=3.0, Detail=4.0), (0.3, (0.33, 0.19, 0.09)), (0.7, (0.46, 0.28, 0.14)))
    graph.output(graph("BsdfPrincipled", Base_Color=graph.mix(hole, tone, (0.012, 0.007, 0.004)), Roughness=0.7))
    for centre, span in ((-0.78, 1.0), (0.84, 0.92)):
        box("pegboard", (centre, wall, 0.17), (span, 0.02, 0.80), board)
        for height in (-0.25, 0.59):
            box("batten", (centre, wall - 0.012, height), (span + 0.06, 0.035, 0.04), beam)
        for side in (-1, 1):
            box("batten", (centre + side * (span / 2 + 0.015), wall - 0.012, 0.17), (0.04, 0.035, 0.88), post)
    y = wall - 0.045

    def hammer(x, z, head=steel):
        cylinder("hammer-handle", (x, y, z), 0.014, 0.27, handle)
        cylinder("hammer-head", (x, y, z + 0.14), 0.02, 0.11, head, (0, math.pi / 2, 0))
        box("claw", (x - 0.07, y, z + 0.146), (0.05, 0.02, 0.018), head, (0, -0.35, 0))

    def wrench(x, z, size):
        box("wrench", (x, y, z), (0.018 * size, 0.008, 0.18 * size), steel)
        for side in (-1, 1):
            cylinder("wrench-end", (x, y, z + side * 0.1 * size), 0.024 * size, 0.01, steel, (math.pi / 2, 0, 0))
            box("wrench-gap", (x, y - 0.004, z + side * 0.112 * size), (0.016 * size, 0.012, 0.026 * size), iron, bevel=0)

    def driver(x, z, material):
        cylinder("driver-grip", (x, y, z + 0.05), 0.016, 0.1, material)
        cylinder("driver-shaft", (x, y, z - 0.06), 0.005, 0.13, steel)

    def saw(x, z, angle):
        mesh = bpy.data.meshes.new("saw")
        teeth = [(0.23 - 0.0125 * i, 0, -0.055 - (0.007 if i % 2 else 0)) for i in range(37)]
        outline = [(-0.22, 0, 0.0), (0.23, 0, 0.055)] + teeth
        mesh.from_pydata(outline, [], [tuple(range(len(outline)))])
        link("saw", mesh, steel, place((x, y, z), (0, angle, 0)))
        turn = place((x, y, z), (0, angle, 0))
        grip = box("saw-grip", (0, 0, 0), (0.10, 0.026, 0.13), handle, bevel=0.012)
        grip.matrix_world = turn @ place((0.28, 0, 0))
        eye = box("saw-eye", (0, 0, 0), (0.045, 0.03, 0.065), iron, bevel=0.01)
        eye.matrix_world = turn @ place((0.285, 0, 0))

    saw(-0.92, 0.45, 0.08)
    saw(-0.88, 0.27, -0.06)
    for index in range(4):
        hammer(-1.16 + 0.13 * index, -0.02, iron if index % 2 else steel)
    for index in range(5):
        wrench(-0.62 + 0.065 * index, 0.02, 1.25 - 0.14 * index)
    for index in range(7):
        driver(0.48 + 0.055 * index, 0.40, [red, blue, handle, green][index % 4])
    for index in range(4):
        wrench(0.93 + 0.08 * index, 0.42, 0.8 + 0.13 * index)
    for index, x in enumerate((0.52, 0.68)):
        ring = lathe("coil", [(0.075 + 0.014 * math.cos(a), 0.014 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 9)], (x, y, 0.13), (red, brass)[index], (math.pi / 2, 0, 0))
        ring.scale = (0.9, 0.9, 1.6)
    hammer(0.86, 0.08, iron)
    hammer(1.0, 0.08)
    for x in (1.12, 1.22):
        box("clamp-bar", (x, y, 0.08), (0.016, 0.012, 0.36), steel)
        box("clamp-jaw", (x + 0.03, y, 0.24), (0.075, 0.02, 0.025), red)
        box("clamp-jaw", (x + 0.03, y, 0.02), (0.075, 0.02, 0.025), red)

    # Bench and what lives on it.
    box("bench", (0, 2.95, -0.47), (3.6, 0.75, 0.07), bench, bevel=0.008)
    box("bench-apron", (0, 2.62, -0.60), (3.5, 0.04, 0.18), beam)
    for x in (-1.5, -0.5, 0.5, 1.5):
        box("bench-leg", (x, 2.65, -0.95), (0.1, 0.1, 0.8), post)
    box("vise-body", (-0.78, 2.66, -0.39), (0.17, 0.16, 0.09), blue, bevel=0.01)
    for offset in (-0.075, 0.03):
        box("vise-jaw", (-0.78, 2.62 + offset, -0.32), (0.18, 0.035, 0.09), iron)
    cylinder("vise-screw", (-0.78, 2.47, -0.38), 0.014, 0.2, steel, (math.pi / 2, 0, 0))
    cylinder("vise-bar", (-0.78, 2.39, -0.38), 0.008, 0.18, steel, (0, math.pi / 2, 0.2))
    for index in range(5):
        box("lumber", (-0.42 + 0.02 * index, 3.12, -0.415 + 0.034 * index), (0.62 - 0.05 * index, 0.13, 0.03), bench, (0, 0, 0.04 * index))
    box("toolbox", (0.98, 3.0, -0.35), (0.40, 0.2, 0.17), red, (0, 0, -0.15), 0.012)
    cylinder("toolbox-handle", (0.98, 3.0, -0.22), 0.012, 0.28, steel, (0, math.pi / 2, -0.15))
    box("plane", (0.62, 2.74, -0.41), (0.23, 0.06, 0.045), handle, (0, 0, 0.35), 0.01)
    sphere("plane-knob", (0.69, 2.765, -0.37), 0.02, brass)
    cylinder("can", (0.70, 3.12, -0.36), 0.055, 0.15, steel)
    for index in range(7):
        rod("brush", (0.70, 3.12, -0.40), (0.70 + 0.07 * math.cos(index), 3.12 + 0.05 * math.sin(index * 2), -0.17 + 0.012 * index), 0.007, handle)
    box("shelf", (0, 3.27, 0.68), (3.2, 0.24, 0.03), bench)
    glass = plain("amber-jar", (0.45, 0.20, 0.05), 0.12)
    for index in range(20):
        x = -1.45 + 0.15 * index
        lathe("jar", [(0, 0), (0.048, 0), (0.048, 0.1), (0.034, 0.115), (0.034, 0.13), (0, 0.13)], (x, 3.25, 0.695), rng.choice([glass, glass, green, steel]))

    # Structure: near enough to slide across the wall as the camera moves.
    box("post", (-0.86, 2.15, 0), (0.13, 0.13, 3.0), post, bevel=0.01)
    box("post", (1.32, 2.85, 0), (0.15, 0.15, 3.0), post, bevel=0.01)
    box("tie-beam", (0, 2.45, 0.50), (4.4, 0.13, 0.15), beam, bevel=0.01)
    box("brace", (-0.66, 2.2, 0.27), (0.50, 0.07, 0.08), beam, (0, -0.80, 0), 0.008)
    box("brace", (1.10, 2.85, 0.32), (0.62, 0.08, 0.09), beam, (0, 0.80, 0), 0.008)
    for index in range(5):
        box("joist", (-1.8 + 0.9 * index, 2.0, 0.82), (0.11, 4.0, 0.17), timber(f"joist{index}", (0.05, 0.02, 0.01), (0.25, 0.12, 0.05), (14, 1, 14)), bevel=0.01)

    bulb, filament = glow("bulb", (1.0, 0.42, 0.11), 13), glow("filament", (1.0, 0.62, 0.25), 260)
    for x, depth, z, size in ((0.50, 1.95, 0.17, 1.0), (-0.52, 2.75, 0.26, 1.0), (0.98, 2.95, 0.36, 0.9), (-1.12, 3.05, 0.44, 0.8)):
        lathe("bulb", [(0.001, -0.062 * size), (0.03 * size, -0.055 * size), (0.045 * size, -0.025 * size), (0.042 * size, 0.005 * size), (0.02 * size, 0.045 * size), (0.014 * size, 0.06 * size)], (x, depth, z), bulb)
        lathe("filament", [(0.012 * size, -0.03 * size), (0.012 * size, 0.02 * size)], (x, depth, z), filament)
        cylinder("socket", (x, depth, z + 0.085 * size), 0.02 * size, 0.055 * size, brass)
        lathe("shade", [(0.022 * size, 0.12 * size), (0.05 * size, 0.105 * size), (0.13 * size, 0.045 * size), (0.128 * size, 0.043 * size)], (x, depth, z), iron)
        rod("flex", (x, depth, z + 0.1), (x, depth, 1.45), 0.004, iron)

    panel("bench-wash", (-0.5, 2.3, 1.30), (-0.6, 3.4, 0.0), (1.6, 0.2), glow("wash", (1.0, 0.84, 0.68), 11))
    panel("bench-wash", (0.9, 2.3, 1.30), (0.9, 3.4, 0.0), (1.2, 0.2), glow("wash2", (1.0, 0.84, 0.68), 10))
    panel("key", (-1.15, -0.25, 0.75), FACE, (0.6, 0.7), glow("key", (1.0, 0.68, 0.42), 10))
    panel("window", (1.9, 0.0, 0.3), FACE, (0.8, 1.2), glow("window", (0.45, 0.62, 1.0), 1.5))
    panel("rim", (0.95, 1.75, 0.70), FACE, (0.3, 0.3), glow("rim", (1.0, 0.50, 0.18), 34))
    return 4.5


def lattice(x, y, seed):
    """Smooth 2D value noise in [-1, 1]."""
    table = np.random.default_rng(seed).uniform(-1, 1, (256, 256))
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    u, v = x - i, y - j
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    at = lambda a, b: table[(i + a) & 255, (j + b) & 255]
    return (at(0, 0) * (1 - u) + at(1, 0) * u) * (1 - v) + (at(0, 1) * (1 - u) + at(1, 1) * u) * v


def fractal(x, y, seed, octaves=5):
    return sum(lattice(x * 2.03**k + 17 * k, y * 2.03**k - 31 * k, seed + k) * 0.5**k for k in range(octaves))


def canyon():
    """Desert Canyon: terraced sandstone, long raking sun, amber haze."""
    scene = bpy.context.scene
    scene.view_settings.exposure = 0.15
    sun_from = Vector((-0.86, -0.36, 0.33)).normalized()
    graph = Graph(scene.world)
    ray = graph("SeparateXYZ", Vector=graph("TexCoord").outputs["Generated"])
    sky = graph.ramp(graph.math("ADD", graph.math("MULTIPLY", ray.outputs["Z"], 1.0), 0.0), (0.0, (0.95, 0.55, 0.27)), (0.07, (0.88, 0.62, 0.42)), (0.17, (0.52, 0.56, 0.62)), (0.5, (0.12, 0.24, 0.48)))
    clouds = graph("TexNoise", Vector=graph("Mapping", Vector=graph("TexCoord").outputs["Generated"], Scale=(2.2, 2.2, 17)), Scale=2.2, Detail=9.0, Roughness=0.6, Distortion=0.4)
    wisps = graph.ramp(clouds, (0.50, (0, 0, 0)), (0.75, (0.55, 0.55, 0.55)))
    graph.output(graph("Background", Color=graph.mix(wisps, sky, (1.0, 0.68, 0.46)), Strength=0.8), "World")
    lamp = bpy.data.lights.new("sun", "SUN")
    lamp.energy, lamp.color, lamp.angle = 6.0, (1.0, 0.60, 0.30), math.radians(1.2)
    sun = bpy.data.objects.new("sun", lamp)
    scene.collection.objects.link(sun)
    sun.matrix_world = aim(sun_from * 100, (0, 0, 0))

    ground = -1.35

    def terrain(x, y):
        wander = 3.2 * fractal(x / 13, y / 13, 11) + 0.9 * fractal(x / 3.1, y / 3.1, 23, 4)
        walls = [
            (-(3.4 + 0.20 * y) - x, 15), (x - (7.5 + 0.20 * y), 12),
            (9 - np.hypot(x + 9, (y - 92) * 0.8), 19), (7 - np.hypot(x - 11, y - 66), 10),
            (13 - np.hypot(x - 32, (y - 128) * 0.7), 24), (20 - np.hypot(x + 34, y - 175), 34), (2.4 - np.hypot(x - 6.3, y - 37), 7.5),
        ]
        height = np.zeros_like(x)
        for inside, tall in walls:
            level = np.clip((inside + wander * min(1, tall / 12)) / (0.42 * tall), 0, 1)
            steps = 5
            whole = np.floor(level * steps)
            part = level * steps - whole
            terraced = (whole + np.clip((part - 0.42) / 0.24, 0, 1) ** 0.8 * 0.86 + part * 0.14) / steps
            height = np.maximum(height, tall * terraced * (1 + 0.10 * fractal(x / 7, y / 7, 41, 3)))
        rough = 0.10 * fractal(x / 5, y / 5, 57) + 0.03 * fractal(x / 0.7, y / 0.7, 71, 3) + 0.012 * np.sin(5.5 * (y + 0.6 * fractal(x / 3, y / 3, 5, 2)) + 1.2 * x)
        return ground + height + rough * (1 + 2.5 * (height > 0.3))

    bearing = np.radians(np.linspace(-46, 46, 1100))
    reach = np.geomspace(1.6, 330, 1250)
    angle, radius = np.meshgrid(bearing, reach)
    x, y = radius * np.sin(angle), radius * np.cos(angle)
    rock = bpy.data.materials.new("sandstone")
    graph = Graph(rock)
    position = graph("NewGeometry")
    parts = graph("SeparateXYZ", Vector=position.outputs["Position"])
    warp = graph("TexNoise", Vector=position.outputs["Position"], Scale=0.16, Detail=5.0)
    layers = graph("CombineXYZ", X=graph.math("MULTIPLY", parts.outputs["X"], 0.012), Y=graph.math("MULTIPLY", parts.outputs["Y"], 0.012),
                   Z=graph.math("ADD", parts.outputs["Z"], graph.math("MULTIPLY", warp, 1.8)))
    strata = graph("TexNoise", Vector=layers, Scale=1.25, Detail=7.0, Roughness=0.7)
    stone = graph.ramp(strata, (0.30, (0.20, 0.055, 0.025)), (0.44, (0.46, 0.15, 0.06)), (0.55, (0.62, 0.27, 0.12)), (0.62, (0.40, 0.12, 0.05)), (0.74, (0.74, 0.42, 0.24)))
    grain = graph("TexNoise", Vector=position.outputs["Position"], Scale=2.5, Detail=9.0, Roughness=0.7)
    sand = graph.ramp(grain, (0.3, (0.44, 0.20, 0.09)), (0.7, (0.66, 0.36, 0.19)))
    flat = graph("MapRange", {"interpolation_type": "SMOOTHSTEP"}, Value=graph("SeparateXYZ", Vector=position.outputs["Normal"]).outputs["Z"], From_Min=0.72, From_Max=0.93)
    bump = graph("Bump", Strength=0.55, Distance=0.12, Height=graph.math("ADD", graph.math("MULTIPLY", strata, 1.6), graph.math("MULTIPLY", grain, 0.5)))
    surface = graph("BsdfPrincipled", Base_Color=graph.mix(flat, stone, sand), Roughness=0.92, Specular_IOR_Level=0.15, Normal=bump)
    # Aerial perspective: distant stone sinks into the horizon colour, for camera rays only.
    haze = graph.math("SUBTRACT", 1.0, graph.math("EXPONENT", graph.math("DIVIDE", graph("CameraData").outputs["View Distance"], -330.0)))
    haze = graph.math("MULTIPLY", haze, graph("LightPath").outputs["Is Camera Ray"])
    graph.output(graph("MixShader", Fac=haze, i1=surface, i2=graph("Emission", Color=(0.80, 0.50, 0.33), Strength=0.75)))
    grid_mesh("terrain", np.stack([x, y, terrain(x, y)], -1), rock)

    rng = np.random.default_rng(9)
    brush = plain("sage", (0.16, 0.17, 0.08), 0.9, noise=0.4, scale=20)
    for index in range(170):
        distance, off = 4 + 45 * rng.random() ** 1.6, rng.uniform(-0.42, 0.42)
        px, py = distance * math.sin(off), distance * math.cos(off)
        pz = float(terrain(np.array([[px]]), np.array([[py]]))[0, 0])
        if pz > ground + 0.4:
            continue
        if index % 3 == 0:  # sagebrush: a burst of stems
            size = rng.uniform(0.12, 0.3)
            vertices, faces = [], []
            for stem in range(60):
                turn, lean = rng.uniform(0, 2 * math.pi), rng.uniform(0.1, 1.2)
                tip = size * rng.uniform(0.6, 1.1) * np.array([math.cos(turn) * math.sin(lean), math.sin(turn) * math.sin(lean), math.cos(lean)])
                side = 0.014 * np.array([-math.sin(turn), math.cos(turn), 0])
                base = len(vertices)
                vertices += [tuple(tip * 0.1 - side * 0.4), tuple(tip * 0.1 + side * 0.4), tuple(tip + side), tuple(tip - side)]
                faces.append((base, base + 1, base + 2, base + 3))
            mesh = bpy.data.meshes.new("sage")
            mesh.from_pydata(vertices, [], faces)
            link("sage", mesh, brush, place((px, py, pz)))
        else:
            size = 0.05 + 0.32 * rng.random() ** 3
            boulder = sphere("boulder", (px, py, pz + size * 0.25), size, rock, squash=0.7, segments=20)
            points = np.empty(len(boulder.data.vertices) * 3, np.float32)
            boulder.data.vertices.foreach_get("co", points)
            points = points.reshape(-1, 3)
            points *= 1 + 0.30 * lattice(points[:, 0] / size * 1.3 + index, points[:, 1] / size * 1.3 + points[:, 2] / size, 3)[:, None]
            boulder.data.vertices.foreach_set("co", points.ravel())
    panel("bounce", (1.7, 1.9, 0.75), FACE, (0.8, 0.9), glow("bounce", (1.0, 0.55, 0.28), 12))
    return 11.0


def nebula():
    """Space Nebula: a dark observatory whose round window opens on glowing gas and stars."""
    rng = random.Random(12)
    scene = bpy.context.scene
    scene.view_settings.exposure = 0.3
    graph = Graph(scene.world)
    direction = graph("TexCoord").outputs["Generated"]
    warp = graph("TexNoise", Vector=direction, Scale=2.6, Detail=5.0)
    bent = graph("VectorMath", i0=direction, i1=graph("VectorMath", {"operation": "SCALE"}, i0=warp.outputs["Color"], Scale=0.55))
    gas = graph("TexNoise", Vector=bent, Scale=3.4, Detail=11.0, Roughness=0.60, Distortion=0.35)
    veins = graph("TexNoise", Vector=bent, Scale=7.5, Detail=9.0, Roughness=0.62, Distortion=0.9)
    hue = graph("TexNoise", Vector=bent, Scale=2.0, Detail=3.0)
    tint = graph.ramp(hue, (0.40, (0.02, 0.42, 0.85)), (0.49, (0.16, 0.10, 0.75)), (0.56, (0.62, 0.06, 0.66)), (0.64, (1.0, 0.22, 0.30)))
    density = graph.ramp(gas, (0.43, (0.004, 0.004, 0.012)), (0.56, (0.16, 0.16, 0.2)), (0.70, (1.5, 1.5, 1.5)))
    lanes = graph.ramp(veins, (0.38, (0.12, 0.10, 0.14)), (0.58, (1, 1, 1)))
    cloud = graph.mix(1.0, graph.mix(1.0, tint, density, "MULTIPLY"), lanes, "MULTIPLY")
    stars = None
    for scale, limit, power in ((95, 0.085, 5.0), (210, 0.10, 2.2), (38, 0.045, 16.0)):
        cell = graph("TexVoronoi", Vector=direction, Scale=scale)
        core = graph.math("POWER", graph.math("MAXIMUM", graph.math("SUBTRACT", 1.0, graph.math("DIVIDE", cell.outputs["Distance"], limit)), 0.0), 1.5)
        chance = graph.math("GREATER_THAN", graph("SeparateColor", Color=cell.outputs["Color"]).outputs[0], 0.55)
        glint = graph.math("MULTIPLY", graph.math("MULTIPLY", core, chance), power)
        stars = glint if stars is None else graph.math("ADD", stars, glint)
    light = graph("AddShader", i0=graph("Background", Color=cloud, Strength=1.45), i1=graph("Background", Color=(0.86, 0.91, 1.0), Strength=stars))
    graph.output(light, "World")

    hull = plain("hull", (0.030, 0.034, 0.045), 0.38, 0.7, noise=0.25, scale=5)
    trim = plain("trim", (0.10, 0.11, 0.14), 0.3, 0.9)
    cyan, violet, amber = glow("cyan", (0.10, 0.75, 1.0), 9), glow("violet", (0.62, 0.16, 1.0), 8), glow("amber", (1.0, 0.45, 0.12), 7)
    window, radius = 4.6, 1.32

    # Bulkhead with a round opening, then rings stepping back to give it depth.
    turns = 96
    inner = [(radius * math.cos(2 * math.pi * i / turns), radius * math.sin(2 * math.pi * i / turns)) for i in range(turns)]
    vertices = [(x, window, z) for x, z in inner] + [(x * 3.4, window, z * 3.4) for x, z in inner]
    mesh = bpy.data.meshes.new("bulkhead")
    mesh.from_pydata(vertices, [], [(i, (i + 1) % turns, turns + (i + 1) % turns, turns + i) for i in range(turns)])
    link("bulkhead", mesh, hull)
    lie = (math.pi / 2, 0, 0)

    def torus(name, major, minor, depth, material):
        profile = [(major + minor * math.cos(a), minor * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 13)]
        lathe(name, profile, (0, depth, 0), material, lie, 128)

    torus("frame", radius + 0.02, 0.065, window - 0.02, trim)
    torus("portal", radius - 0.055, 0.011, window - 0.05, cyan)
    torus("frame-outer", radius + 0.24, 0.03, window - 0.03, trim)
    torus("frame-deep", radius + 0.01, 0.05, window + 0.35, trim)
    for index in range(24):
        a = 2 * math.pi * (index + 0.5) / 24
        box("bolt-rib", ((radius + 0.14) * math.cos(a), window - 0.04, (radius + 0.14) * math.sin(a)), (0.13, 0.05, 0.03), trim, (0, -a, 0))
    for index in range(3):  # slim mullions
        a = math.radians(18 + 60 * index)
        rod("mullion", (radius * math.cos(a), window + 0.30, radius * math.sin(a)), (-radius * math.cos(a), window + 0.30, -radius * math.sin(a)), 0.012, trim)

    # Side bays: ribs, consoles and tell-tales that parallax against the window.
    for side in (-1, 1):
        for index in range(5):
            depth = 1.9 + 0.62 * index
            box("rib", (side * (1.02 + 0.115 * index + 0.12 * (index == 0)), depth, 0), (0.10, 0.12, 3.0), hull, (0, 0, side * 0.25), 0.02)
            if index in (1, 3):
                box("rib-light", (side * (0.955 + 0.115 * index), depth - 0.055, 0.0), (0.008, 0.008, 1.7), cyan if side < 0 else violet, bevel=0)
        box("console", (side * 1.12, 3.55, -0.75), (0.95, 0.5, 0.55), hull, (0.25, 0, side * -0.35), 0.02)
        for index in range(34):
            x, z = side * rng.uniform(0.74, 1.42), rng.uniform(-0.60, -0.47)
            box("tell-tale", (x, 3.32 + abs(x) * 0.12, z), (0.016, 0.01, 0.010), rng.choice([cyan, cyan, violet, amber]), bevel=0)
        box("display", (side * 1.12, 3.47, -0.27), (0.42, 0.02, 0.24), glow("display", (0.01, 0.10, 0.16), 0.8), (0, 0, side * -0.35))
        for index in range(7):
            box("trace", (side * 1.12 + 0.03 * index - 0.09, 3.43, -0.35 + 0.05 * rng.random()), (0.012, 0.01, 0.03 + 0.12 * rng.random()), cyan, (0, 0, side * -0.35), 0)
    # Telescope, silhouetted against the glow.
    tube = Vector((-0.62, 3.9, -0.22))
    sight = Vector((0.52, 0.55, 0.60)).normalized()
    turn = sight.to_track_quat("Z", "Y").to_matrix().to_4x4()
    lathe("telescope", [(0, -0.40), (0.10, -0.40), (0.10, -0.12), (0.135, -0.10), (0.135, 0.45), (0.15, 0.46), (0.15, 0.50), (0.12, 0.50)], (0, 0, 0), trim).matrix_world = Matrix.Translation(tube) @ turn
    rod("telescope-mount", (tube.x, tube.y, -1.4), tube, 0.05, hull)
    box("deck", (0, 2.6, -1.42), (7, 6, 0.1), plain("deck", (0.02, 0.022, 0.03), 0.12, 0.6), bevel=0)
    box("roof", (0, 2.6, 1.55), (7, 6, 0.1), hull, bevel=0)

    # Drifting gas sheets in front of the sky, so the nebula itself has depth.
    for index, (depth, colour) in enumerate(((7.5, (0.10, 0.45, 1.0)), (12, (0.75, 0.12, 0.85)), (19, (0.15, 0.25, 1.0)))):
        veil = bpy.data.materials.new("veil")
        graph = Graph(veil)
        spot = graph("TexCoord").outputs["Object"]
        noise = graph("TexNoise", Vector=graph("VectorMath", i0=spot, i1=(index * 7.0, 3.0, 0)), Scale=2.6 / depth * 2.2, Detail=9.0, Roughness=0.6, Distortion=1.1)
        thick = graph.ramp(noise, (0.50, (0, 0, 0)), (0.80, (1, 1, 1)))
        graph.output(graph("AddShader", i0=graph("BsdfTransparent"), i1=graph("Emission", Color=colour, Strength=graph.math("MULTIPLY", thick, 0.32))))
        panel("veil", (0, depth, 0), (0, 0, 0), (depth * 1.6, depth * 1.2), veil)
    panel("key", (-1.0, -0.35, 0.55), FACE, (0.6, 0.8), glow("key", (0.62, 0.42, 1.0), 6.5))
    panel("fill", (1.6, 0.0, -0.1), FACE, (0.7, 1.0), glow("fill", (0.10, 0.50, 0.85), 1.7))
    panel("rim", (1.05, 1.95, 0.55), FACE, (0.25, 0.7), glow("rim", (0.12, 0.72, 1.0), 26))
    panel("rim", (-1.1, 1.95, 0.60), FACE, (0.25, 0.6), glow("rim2", (0.85, 0.18, 1.0), 13))
    return 8.0


SETS = dict(workshop=workshop, canyon=canyon, nebula=nebula)


def main():
    job_path, frames, scratch = sys.argv[sys.argv.index("--") + 1:]
    job = json.loads(Path(job_path).read_text())
    lens = job["lens"]
    for name in job["scenes"]:
        scene = reset(lens["width"], lens["height"], job["samples"])
        fstop = SETS[name]()
        normals, radiance = probe(scratch)
        np.savez(f"{scratch}/probe_{name}.npz", normals=normals, radiance=radiance)
        camera = add_camera("acam", lens, fstop)
        scene.camera = camera
        started = time.time()
        for order, index in enumerate(job["frames"]):
            set_pose(camera, np.array(job["poses"][index]))
            render(f"{frames}/bg_{name}_{index:04d}.jpg", 96)
            progress(f"scene {name}", order, len(job["frames"]), started)


main()
