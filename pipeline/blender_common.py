"""Cycles helpers shared by blender_sample.py and blender_render_bg.py (runs inside Blender)."""
import math
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

from geometry import BLENDER_FROM_WORLD, SET_FROM_BLENDER, SUBJECT_DISTANCE


def reset(width, height, samples, look="AgX - Medium High Contrast", exposure=0.0):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    preferences = bpy.context.preferences.addons["cycles"].preferences
    scene.cycles.device = "CPU"
    try:
        preferences.compute_device_type = "METAL"
        preferences.get_devices()
        gpus = [device for device in preferences.devices if device.type == "METAL"]
        for device in preferences.devices:
            device.use = device.type == "METAL"
        if gpus:
            scene.cycles.device = "GPU"
    except TypeError:
        pass  # no Metal in this build
    print("cycles device:", scene.cycles.device, flush=True)
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = 5
    scene.cycles.transparent_max_bounces = 12
    scene.cycles.sample_clamp_indirect = 4
    scene.cycles.caustics_reflective = scene.cycles.caustics_refractive = False
    scene.render.use_persistent_data = True
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = look
    scene.view_settings.exposure = exposure
    scene.world = bpy.data.worlds.new("world")
    return scene


def nodes_of(owner):
    if not owner.node_tree:
        owner.use_nodes = True
    return owner.node_tree.nodes, owner.node_tree.links


class Graph:
    """Terse node building: graph("TexNoise", Scale=4, Vector=socket) returns the node."""

    def __init__(self, owner):
        self.nodes, self.links = nodes_of(owner)
        self.nodes.clear()

    def __call__(self, kind, props=None, **inputs):
        node = self.nodes.new("ShaderNode" + kind)
        for key, value in (props or {}).items():
            setattr(node, key, value)
        for key, value in inputs.items():
            name = key.replace("_", " ")
            self.set(node.inputs[int(name[1:])] if name[0] == "i" and name[1:].isdigit() else node.inputs[name], value)
        return node

    def set(self, socket, value):
        if isinstance(value, bpy.types.Node):
            value = next(output for output in value.outputs if output.enabled)
        if isinstance(value, bpy.types.NodeSocket):
            self.links.new(value, socket)
        else:
            if socket.type == "RGBA" and len(value) == 3:
                value = (*value, 1)
            socket.default_value = value

    def math(self, operation, *values):
        node = self.nodes.new("ShaderNodeMath")
        node.operation = operation
        for socket, value in zip(node.inputs, values):
            self.set(socket, value)
        return node

    def ramp(self, value, *stops):
        node = self("ValToRGB", Fac=value)
        elements = node.color_ramp.elements
        while len(elements) < len(stops):
            elements.new(0.5)
        for element, (position, colour) in zip(elements, stops):
            element.position = position
            element.color = (*colour, 1) if len(colour) == 3 else colour
        return node

    def mix(self, factor, first, second, blend="MIX"):
        node = self("Mix", {"data_type": "RGBA", "blend_type": blend})
        for index, value in ((0, factor), (6, first), (7, second)):
            self.set(node.inputs[index], value)
        return node.outputs[2]

    def output(self, surface, kind="Material"):
        self("Output" + kind, Surface=surface)


def plain(name, colour, roughness=0.6, metallic=0.0, noise=0.0, scale=8.0, bump=0.0):
    material = bpy.data.materials.new(name)
    graph = Graph(material)
    base, extra = colour, {}
    if noise or bump:
        texture = graph("TexNoise", Vector=graph("TexCoord").outputs["Object"], Scale=scale, Detail=6.0)
        dark = [channel * (1 - noise) for channel in colour]
        light = [min(1, channel * (1 + noise)) for channel in colour]
        base = graph.ramp(texture, (0.3, dark), (0.7, light))
        if bump:
            extra["Normal"] = graph("Bump", Strength=bump, Distance=0.01, Height=texture)
    graph.output(graph("BsdfPrincipled", Base_Color=base, Roughness=roughness, Metallic=metallic, **extra))
    material.diffuse_color = (*colour, 1)
    return material


def glow(name, colour, strength):
    material = bpy.data.materials.new(name)
    graph = Graph(material)
    graph.output(graph("Emission", Color=colour, Strength=strength))
    material.diffuse_color = (*colour, 1)
    return material


def link(name, mesh, material, matrix=None, smooth=False):
    thing = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(thing)
    if material and not mesh.materials:
        mesh.materials.append(material)
    if matrix is not None:
        thing.matrix_world = matrix
    if smooth:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    return thing


def place(position, rotation=(0, 0, 0)):
    return Matrix.Translation(position) @ Matrix.Rotation(rotation[2], 4, "Z") @ Matrix.Rotation(rotation[1], 4, "Y") @ Matrix.Rotation(rotation[0], 4, "X")


def box(name, position, size, material, rotation=(0, 0, 0), bevel=0.004):
    x, y, z = (value / 2 for value in size)
    corners = [(i, j, k) for i in (-x, x) for j in (-y, y) for k in (-z, z)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(corners, [], faces)
    thing = link(name, mesh, material, place(position, rotation))
    if bevel and min(size) > 3 * bevel:
        modifier = thing.modifiers.new("bevel", "BEVEL")
        modifier.width, modifier.segments = bevel, 2
    return thing


def lathe(name, profile, position, material, rotation=(0, 0, 0), segments=32):
    """Revolve (radius, height) pairs about local Z."""
    vertices, faces = [], []
    for radius, height in profile:
        for index in range(segments):
            angle = 2 * math.pi * index / segments
            vertices.append((radius * math.cos(angle), radius * math.sin(angle), height))
    for ring in range(len(profile) - 1):
        for index in range(segments):
            after = (index + 1) % segments
            faces.append((ring * segments + index, ring * segments + after, (ring + 1) * segments + after, (ring + 1) * segments + index))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    thing = link(name, mesh, material, place(position, rotation), smooth=True)
    if len(profile) == 4 and profile[0][0] == 0:  # cylinder: keep crisp caps
        mesh.polygons.foreach_set("use_smooth", [ring == 1 for ring in range(3) for _ in range(segments)])
    return thing


def cylinder(name, position, radius, length, material, rotation=(0, 0, 0), segments=24):
    half = length / 2
    return lathe(name, [(0, -half), (radius, -half), (radius, half), (0, half)], position, material, rotation, segments)


def rod(name, start, end, radius, material):
    start, end = Vector(start), Vector(end)
    direction = end - start
    thing = cylinder(name, (0, 0, 0), radius, direction.length, material, segments=12)
    thing.matrix_world = Matrix.Translation((start + end) / 2) @ direction.to_track_quat("Z", "Y").to_matrix().to_4x4()
    return thing


def sphere(name, position, radius, material, squash=1.0, segments=24):
    profile = [(max(radius * math.sin(math.pi * index / 16), 1e-5), -radius * squash * math.cos(math.pi * index / 16)) for index in range(17)]
    return lathe(name, profile, position, material, segments=segments)


def aim(position, target):
    return Matrix.Translation(position) @ (Vector(target) - Vector(position)).to_track_quat("-Z", "Y").to_matrix().to_4x4()


def panel(name, position, target, size, material):
    """Emissive card facing target: a light every camera, reflection and probe can see."""
    x, y = size[0] / 2, size[1] / 2
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0)], [], [(0, 3, 2, 1)])
    return link(name, mesh, material, aim(position, target))


def grid_mesh(name, points, material, uv=None, smooth=True):
    rows, columns = points.shape[:2]
    index = np.arange(rows * columns).reshape(rows, columns)
    faces = np.stack([index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]], -1).reshape(-1, 4)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(rows * columns)
    mesh.vertices.foreach_set("co", points.astype(np.float32).ravel())
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces.ravel().astype(np.int32))
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 4, dtype=np.int32))
    if uv is not None:
        layer = mesh.uv_layers.new(name="uv")
        layer.uv.foreach_set("vector", uv.reshape(-1, 2)[faces.ravel()].astype(np.float32).ravel())
    mesh.update(calc_edges=True)
    return link(name, mesh, material, smooth=smooth)


def add_camera(name, lens, fstop=None, focus=SUBJECT_DISTANCE):
    data = bpy.data.cameras.new(name)
    thing = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(thing)
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = lens.get("sensor_width_mm", 36.0)
    data.lens = lens["fx"] * data.sensor_width / lens["width"]
    data.shift_x = -(lens["cx"] - lens["width"] / 2) / lens["width"]
    data.shift_y = (lens["cy"] - lens["height"] / 2) / lens["width"]
    data.clip_start, data.clip_end = 0.02, 5000
    if fstop:
        data.dof.use_dof = True
        data.dof.focus_distance, data.dof.aperture_fstop = focus, fstop
        data.dof.aperture_blades = 7
    return thing


def set_pose(camera, world_from_camera):
    camera.matrix_world = Matrix((BLENDER_FROM_WORLD @ world_from_camera).tolist())


def render(path, quality=95):
    scene = bpy.context.scene
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = quality
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def probe(scratch, size=40, radius=0.11):
    """Render a white diffuse ball where the subject stands, from six sides.

    Returns set-frame normals and the ball's linear radiance (irradiance / pi)."""
    scene = bpy.context.scene
    centre = Vector((0, SUBJECT_DISTANCE + 0.05, 0.0))
    white = bpy.data.materials.new("probe")
    graph = Graph(white)
    graph.output(graph("BsdfDiffuse", Color=(1, 1, 1)))
    ball = sphere("probe", centre, radius, white, segments=64)
    data = bpy.data.cameras.new("probe")
    data.type, data.ortho_scale, data.clip_start = "ORTHO", 2 * radius, 0.001
    camera = bpy.data.objects.new("probe-camera", data)
    scene.collection.objects.link(camera)
    kept = scene.camera, scene.render.resolution_x, scene.render.resolution_y, scene.cycles.samples
    scene.camera, scene.render.resolution_x, scene.render.resolution_y, scene.cycles.samples = camera, size, size, 192
    scene.render.image_settings.file_format = "OPEN_EXR"
    normals, values = [], []
    axis = (np.arange(size) + 0.5) / size * 2 - 1
    u, v = np.meshgrid(axis, axis)
    disc = u**2 + v**2 < 0.8
    for index, direction in enumerate([(0, -1, 0), (0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)]):
        camera.matrix_world = aim(centre + Vector(direction) * (radius + 0.02), centre)
        path = f"{scratch}/probe_{index}.exr"
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(path)
        pixels = np.empty(size * size * 4, np.float32)
        image.pixels.foreach_get(pixels)
        bpy.data.images.remove(image)
        local = np.stack([u, v, np.sqrt(np.maximum(1 - u**2 - v**2, 0))], -1)[disc]
        rotation = np.array(camera.matrix_world.to_3x3())
        normals.append(local @ rotation.T @ SET_FROM_BLENDER.T)
        values.append(pixels.reshape(size, size, 4)[..., :3][disc])
    scene.camera, scene.render.resolution_x, scene.render.resolution_y, scene.cycles.samples = kept
    bpy.data.objects.remove(ball)
    bpy.data.objects.remove(camera)
    return np.concatenate(normals), np.concatenate(values) * 2.0**scene.view_settings.exposure


def progress(label, index, count, started):
    if index % 8 == 7 or index + 1 == count:
        print(f"{label} {index + 1}/{count}  {time.time() - started:.1f}s", flush=True)
