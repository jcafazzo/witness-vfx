"""Registers TrueDepth depth and normals into the A-Cam view through the calibrated rig."""
import cv2 as cv
import numpy as np

from geometry import FLIP_Y, pixel_rays, project


def register(root, manifest, index, acam_from_iphone):
    """Returns A-Cam depth (0 = none) and A-Cam-space unit normals, holes closed."""
    front, acam = manifest["intrinsics"]["front"], manifest["intrinsics"]["acam"]
    folder = root / manifest["files"]["truedepth_dir"]
    raw = cv.imread(str(folder / f"depth_{index:04d}.png"), cv.IMREAD_UNCHANGED)
    picture = cv.imread(str(folder / f"normal_{index:04d}.png"), cv.IMREAD_UNCHANGED)
    if raw is None or picture is None:
        raise FileNotFoundError(f"TrueDepth frame {index} in {folder}")
    depth = raw.astype(np.float32) * manifest.get("truedepth_unit_m", 0.001)
    normals = picture[..., ::-1].astype(np.float32) / np.iinfo(picture.dtype).max * 2 - 1
    acam_from_front = acam_from_iphone @ FLIP_Y
    valid = depth > 0
    points = (pixel_rays(front) * depth[..., None]).astype(np.float32)

    # Oversample 3x so the forward splat leaves no cracks; drop quads spanning depth edges.
    scale = 3
    big = lambda image: cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_LINEAR)
    solid = big(valid.astype(np.float32)) > 0.999
    flat = cv.dilate(depth, np.ones((3, 3))) - cv.erode(np.where(valid, depth, 9).astype(np.float32), np.ones((3, 3))) < 0.03
    solid &= (big(flat.astype(np.float32)) > 0.5) | (cv.resize(valid.astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv.INTER_NEAREST) > 0)
    points, normals = big(points)[solid], big(normals)[solid]
    points = points @ acam_from_front[:3, :3].T + acam_from_front[:3, 3]
    normals = normals @ acam_from_front[:3, :3].T
    u, v, z = project(points, acam)
    height, width = acam["height"], acam["width"]
    column, row = np.floor(u).astype(int), np.floor(v).astype(int)
    keep = (column >= 0) & (column < width) & (row >= 0) & (row < height) & (z > 0)
    where, z, normals = (row * width + column)[keep], z[keep], normals[keep]
    nearest = np.full(height * width, np.inf)
    np.minimum.at(nearest, where, z)
    front_layer = z < nearest[where] + 0.012
    where, z, normals = where[front_layer], z[front_layer], normals[front_layer]
    count = np.bincount(where, minlength=height * width).astype(np.float32)
    total = lambda values: np.bincount(where, values, height * width).reshape(height, width).astype(np.float32)
    count = count.reshape(height, width)
    out = total(z) / np.maximum(count, 1)
    field = np.stack([total(normals[:, axis]) for axis in range(3)], -1) / np.maximum(count, 1)[..., None]
    mask = (count > 0).astype(np.uint8)
    # Close small parallax holes from their surroundings.
    closed = cv.morphologyEx(mask, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)))
    weight = cv.GaussianBlur(mask.astype(np.float32), (0, 0), 2.0)
    fill = lambda image: cv.GaussianBlur(image * (mask if image.ndim == 2 else mask[..., None]), (0, 0), 2.0) / np.maximum(weight if image.ndim == 2 else weight[..., None], 1e-4)
    hole = (closed > 0) & (mask == 0)
    out, field = np.where(hole, fill(out), out), np.where(hole[..., None], fill(field), field)
    field /= np.maximum(np.linalg.norm(field, axis=2, keepdims=True), 1e-6)
    return out * (closed > 0), field * (closed > 0)[..., None]


def spread_normals(normals, depth):
    """Extend normals past the depth silhouette so wispy hair is lit like its nearest surface."""
    mask = depth > 0
    _, labels = cv.distanceTransformWithLabels((~mask).astype(np.uint8), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL)
    lookup = np.zeros((labels.max() + 1, 3), np.float32)
    lookup[labels[mask]] = normals[mask]
    return lookup[labels]
