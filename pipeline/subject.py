"""Synthetic talent: a relief head-and-shoulders surface textured with portrait.png.

portrait.png is an AI-generated person (see its C2PA metadata). The relief is built along
the portrait camera's rays, so from the neutral A-Cam pose it reproduces the portrait and
from any other pose it gives true 3D parallax, depth and normals.
"""
from pathlib import Path

import cv2 as cv
import numpy as np

from geometry import SUBJECT_DISTANCE, project

SIDE, BOTTOM, STEP = 300, 450, 6
METRES_PER_PX = 0.35 / 1170
CENTRE_X, CENTRE_Y = 628.0, 475.0  # portrait pixel on the A-Cam axis
FACE_DEPTH = 230.0  # relief height (px) lying at SUBJECT_DISTANCE


def cutout(image):
    """Key the portrait off its white background; returns linear-safe colour and alpha."""
    rgb = image.astype(np.float32) / 255
    distance = np.linalg.norm(1 - rgb, axis=2)
    white = (distance < 0.09).astype(np.uint8)
    flood = np.pad(white, 1, constant_values=1)
    cv.floodFill(flood, None, (0, 0), 2)
    background = (flood[1:-1, 1:-1] == 2).astype(np.uint8)
    # White trapped between curls never touches the flood fill, so key it by brightness.
    rows, columns = np.indices(white.shape)
    outside_face = ((columns - 628) / 235) ** 2 + ((rows - 480) / 330) ** 2 > 1
    background |= ((distance < 0.75) & (rows < 440) & outside_face & (rgb.min(2) > 0.5)).astype(np.uint8)
    solid = cv.erode(cv.morphologyEx(1 - background, cv.MORPH_OPEN, np.ones((9, 9))), np.ones((13, 13)))
    # Nearest interior colour stands in for the pure foreground colour along the edge.
    _, labels = cv.distanceTransformWithLabels(1 - solid, cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL)
    lookup = np.zeros((labels.max() + 1, 3), np.float32)
    smooth = cv.blur(rgb * solid[..., None], (15, 15)) / np.maximum(cv.blur(solid.astype(np.float32), (15, 15)), 1e-3)[..., None]
    lookup[labels[solid > 0]] = smooth[solid > 0]
    pure = lookup[labels]
    ray = 1 - pure
    alpha = np.clip(((1 - rgb) * ray).sum(2) / np.maximum((ray**2).sum(2), 0.02), 0, 1)
    alpha = np.where(solid > 0, 1, np.clip((alpha - 0.06) / 0.88, 0, 1))
    near = cv.dilate(solid, np.ones((61, 61)))
    alpha = (alpha * near).astype(np.float32)
    edge = alpha[..., None]
    colour = np.where(edge > 0.98, rgb, np.clip((rgb - (1 - edge)) / np.maximum(edge, 0.15), 0, 1) * edge + pure * (1 - edge))
    return colour.astype(np.float32), alpha


def extend(plane):
    """Continue the shoulders past the portrait crop so no camera ever sees its border."""
    height, width = plane.shape[:2]
    x, y = np.meshgrid(np.arange(-SIDE, width + SIDE, dtype=np.float32), np.arange(height + BOTTOM, dtype=np.float32))
    beyond = np.maximum(np.maximum(-x, x - (width - 1)), 0)
    sample_x = np.where(x < 0, -x, np.where(x > width - 1, 2 * (width - 1) - x, x))
    sample_y = y - 1.25 * beyond
    sample_y = np.where(sample_y > height - 1, 2 * (height - 1) - sample_y, sample_y)
    sample_y = np.where((beyond > 0) & (sample_y < 780), -9, sample_y)
    border = 0 if plane.ndim == 2 else (1, 1, 1)
    return cv.remap(plane, sample_x, sample_y.astype(np.float32), cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=border)


def relief(colour, alpha):
    """Height towards the camera, in portrait pixels."""
    height, width = alpha.shape
    x, y = np.meshgrid(np.arange(width) - SIDE, np.arange(height))
    x, y = x.astype(np.float32), y.astype(np.float32)

    def blob(cx, cy, sx, sy):
        return np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))

    def pair(offset, cy, sx, sy):
        return blob(CENTRE_X - offset, cy, sx, sy) + blob(CENTRE_X + offset, cy, sx, sy)

    rows = [-20, 60, 150, 300, 450, 640, 750, 830, 890]
    half = np.interp(y, rows, [120, 225, 300, 330, 325, 262, 222, 178, 105]).astype(np.float32)
    front = np.interp(y, rows, [40, 170, 245, 292, 288, 292, 288, 280, 215]).astype(np.float32)
    across = np.clip(np.abs(x - CENTRE_X) / half, 0, 1)
    head = front * (1 - across**2.2) ** 0.55
    head[y > 895] = -400
    neck = 105 * np.sqrt(np.clip(1 - ((x - CENTRE_X) / 235) ** 2, 0, 1)) - 0.10 * (y - 900)
    neck[(np.abs(x - CENTRE_X) > 234) | (y < 640)] = -400
    side = (x - CENTRE_X) / 760
    torso = 95 - 260 * side**2 + 55 * blob(CENTRE_X - 270, 1050, 80, 120) + 55 * blob(CENTRE_X + 270, 1050, 80, 120)
    torso[y < 790] = -400
    torso = torso - 110 * blob(CENTRE_X, 930, 150, 120)
    z = np.maximum(np.maximum(head, neck), torso)
    z = np.maximum(z, -260)
    z = cv.GaussianBlur(z, (0, 0), 9)

    ridge = np.interp(y, [415, 470, 580, 612, 655], [2, 20, 74, 60, 0]).astype(np.float32)
    ridge_width = np.interp(y, [425, 520, 600, 640], [30, 30, 34, 30]).astype(np.float32)
    z += ridge * np.exp(-0.5 * ((x - CENTRE_X) / ridge_width) ** 2)
    z += 20 * pair(42, 600, 20, 20)  # alae
    z -= 24 * pair(108, 462, 52, 32)  # orbits
    z += 15 * pair(110, 463, 34, 20)  # eyeballs
    z += 11 * pair(112, 405, 62, 24)  # brow
    z += 22 * pair(160, 570, 62, 55)  # cheekbones
    z -= 12 * pair(165, 710, 40, 60)
    z += 10 * blob(CENTRE_X, 685, 48, 13) + 13 * blob(CENTRE_X, 715, 44, 13) - 7 * blob(CENTRE_X, 700, 60, 5)
    z -= 7 * blob(CENTRE_X, 752, 48, 14)
    z += 24 * blob(CENTRE_X, 815, 62, 38)  # chin
    z += 26 * pair(292, 545, 18, 75)  # ears

    # Hair and cloth relief comes from the portrait itself.
    light = colour.mean(2)
    detail = cv.GaussianBlur(light, (0, 0), 3) - cv.GaussianBlur(light, (0, 0), 22)
    hair = cv.GaussianBlur(((light < 0.27) & (y < 460)).astype(np.float32), (0, 0), 14)
    cloth = cv.GaussianBlur((y > 930).astype(np.float32), (0, 0), 30)
    z += np.clip(detail, -0.2, 0.2) * (120 * hair + 60 * cloth) + 16 * hair

    inside = cv.distanceTransform((alpha > 0.5).astype(np.uint8), cv.DIST_L2, 5)
    rim = 1 - np.clip(inside / 55, 0, 1)
    z -= 60 * (1 - np.sqrt(np.clip(1 - rim**2, 0, 1)))
    return cv.GaussianBlur(z, (0, 0), 5)


class Subject:
    def __init__(self):
        image = cv.imread(str(Path(__file__).with_name("portrait.png")))
        if image is None:
            raise FileNotFoundError("pipeline/portrait.png")
        colour, alpha = cutout(image)
        self.colour, self.alpha = np.clip(extend(colour), 0, 1), np.clip(extend(alpha), 0, 1)
        z = relief(self.colour, self.alpha)
        height, width = z.shape
        rows, columns = np.arange(0, height, STEP), np.arange(0, width, STEP)
        px, py = np.meshgrid(columns.astype(np.float32), rows.astype(np.float32))
        self.uv = np.stack([(px + 0.5) / width, 1 - (py + 0.5) / height], -1)
        depth = SUBJECT_DISTANCE - (z[np.ix_(rows, columns)] - FACE_DEPTH) * METRES_PER_PX
        spread = depth * METRES_PER_PX / SUBJECT_DISTANCE
        # Neutral-pose A-Cam space, which is also the "set" frame centred on the A-Cam.
        self.rest = np.stack([(px - SIDE - CENTRE_X) * spread, -(py - CENTRE_Y) * spread, -depth], -1).astype(np.float32)
        # cv.resize puts dense sample j of the 4x surface at grid coordinate (j + 0.5) / 4 - 0.5.
        at = lambda length: ((np.arange(length * 4, dtype=np.float32) + 0.5) / 4 - 0.5) * STEP
        grid_x, grid_y = np.meshgrid(at(len(columns)), at(len(rows)))
        self.dense_alpha = cv.remap(cv.GaussianBlur(self.alpha, (0, 0), 0.6), grid_x, grid_y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)

    def posed(self, phase):
        """Surface at one instant of the performance: a small head turn, nod and breath."""
        yaw, pitch, roll = np.radians([2.6 * np.sin(phase + 0.7), 1.3 * np.sin(2 * phase), 0.9 * np.sin(phase - 0.6)])
        cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
        turn = (np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
                @ np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]))
        pivot = np.array([0, -0.15, -SUBJECT_DISTANCE - 0.05])
        weight = np.clip((self.rest[..., 1:2] + 0.20) / 0.10, 0, 1)
        weight = weight * weight * (3 - 2 * weight)
        moved = (self.rest - pivot) @ turn.T + pivot
        out = self.rest * (1 - weight) + moved * weight
        out[..., 2] += 0.0022 * np.sin(phase) * (1 - weight[..., 0])
        out[..., 1] += 0.0015 * np.sin(phase)
        return out.astype(np.float32)

    def splat(self, surface, camera_from_set, lens):
        """Dense z-buffered splat. Returns depth (m, 0 = none), camera-space normals, coverage."""
        height, width = lens["height"], lens["width"]
        points = surface @ camera_from_set[:3, :3].T.astype(np.float32) + camera_from_set[:3, 3].astype(np.float32)
        points = cv.resize(points, None, fx=4, fy=4, interpolation=cv.INTER_LINEAR)
        normals = np.cross(cv.Sobel(points, cv.CV_32F, 0, 1, ksize=5), cv.Sobel(points, cv.CV_32F, 1, 0, ksize=5))
        normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-12)
        u, v, depth = project(points, lens)
        column, row = np.floor(u).astype(int), np.floor(v).astype(int)
        keep = (column >= 0) & (column < width) & (row >= 0) & (row < height)
        index = (row * width + column)[keep]
        depth, normals, alpha = depth[keep], normals[keep], self.dense_alpha[keep]
        nearest = np.full(height * width, np.inf, np.float32)
        solid = alpha > 0.4
        np.minimum.at(nearest, index[solid], depth[solid])
        front = depth < nearest[index] + 0.012
        index, depth, normals, alpha = index[front], depth[front], normals[front], alpha[front]

        def gather(values):
            return np.bincount(index, values, height * width)

        count = np.maximum(gather(None), 1)
        coverage = (gather(alpha) / count).reshape(height, width)
        weight = np.maximum(gather(alpha), 1e-6)
        out_depth = (gather(alpha * depth) / weight).reshape(height, width)
        out_normal = np.stack([gather(alpha * normals[:, axis]) / weight for axis in range(3)], 1).reshape(height, width, 3)
        out_normal /= np.maximum(np.linalg.norm(out_normal, axis=2, keepdims=True), 1e-6)
        out_depth[coverage < 0.05] = 0
        return out_depth.astype(np.float32), out_normal.astype(np.float32), coverage.astype(np.float32)
