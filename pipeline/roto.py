"""Green-screen-free matting: TrueDepth trimap, GrabCut, local colour unmixing, guided filter."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from geometry import load_take, rig_transform
from truedepth import register


def guided_filter(guide, source, radius, epsilon):
    """Colour guided filter (He et al.): edge-aware smoothing of source following guide."""
    window = (2 * radius + 1, 2 * radius + 1)
    mean = lambda image: cv.blur(image, window)
    average, base = mean(guide), mean(source)
    covariance = mean(guide * source[..., None]) - average * base[..., None]
    second = mean((guide[..., :, None] * guide[..., None, :]).reshape(*source.shape, 9)).reshape(*source.shape, 3, 3)
    second = second - average[..., :, None] * average[..., None, :] + epsilon * np.eye(3, dtype=np.float32)
    slope = np.linalg.solve(second, covariance[..., None])[..., 0]
    offset = base - (slope * average).sum(-1)
    return (mean(slope.astype(np.float32)) * guide).sum(-1) + mean(offset.astype(np.float32))


def local_colour(image, mask, sigma):
    """Mean colour of the masked pixels around every pixel, falling back to wider windows."""
    total, weight = np.zeros_like(image), np.zeros(image.shape[:2], np.float32)
    for scale, gain in ((sigma, 1.0), (sigma * 3, 1e-2), (sigma * 10, 1e-4)):
        total += gain * cv.GaussianBlur(image * mask[..., None], (0, 0), scale)
        weight += gain * cv.GaussianBlur(mask, (0, 0), scale)
    return total / np.maximum(weight, 1e-9)[..., None]


def matte(image, depth):
    prior = (depth > 0).astype(np.uint8)
    if prior.mean() < 0.01:
        raise ValueError("TrueDepth sees no subject")
    parts, labels, stats, _ = cv.connectedComponentsWithStats(prior)
    prior = (labels == 1 + np.argmax(stats[1:, cv.CC_STAT_AREA])).astype(np.uint8)
    disc = lambda size: cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
    # The subject leaves through the bottom edge, so do not erode there.
    padded = cv.copyMakeBorder(prior, 0, 20, 0, 0, cv.BORDER_REPLICATE)
    inside = cv.erode(padded, disc(9))[:len(prior)]
    outside = 1 - cv.dilate(prior, disc(15))
    band = (inside == 0) & (outside == 0)
    trimap = np.where(inside, cv.GC_FGD, np.where(outside, cv.GC_BGD, np.where(prior, cv.GC_PR_FGD, cv.GC_PR_BGD))).astype(np.uint8)
    cv.setRNGSeed(1)
    # GrabCut only needs colours near the silhouette; far background would skew its model.
    near = cv.dilate(prior, disc(71)) > 0
    y, x = np.where(near)
    crop = np.s_[y.min():y.max() + 1, x.min():x.max() + 1]
    cut = trimap[crop].copy()
    cv.grabCut(image[crop], cut, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv.GC_INIT_WITH_MASK)
    hard = np.zeros(prior.shape, np.float32)
    hard[crop] = (cut == cv.GC_FGD) | (cut == cv.GC_PR_FGD)
    hard = cv.morphologyEx(hard, cv.MORPH_OPEN, disc(3))
    hard = np.maximum(hard, inside)

    colour = image.astype(np.float32) / 255
    soft = guided_filter(colour, cv.GaussianBlur(hard, (0, 0), 0.8), 4, 2e-4)
    # Where subject and background colours differ, solve I = aF + (1-a)B directly.
    foreground = local_colour(colour, cv.erode(inside, disc(3)).astype(np.float32), 4)
    background = local_colour(colour, outside.astype(np.float32), 4)
    contrast = foreground - background
    power = (contrast**2).sum(2)
    unmixed = np.clip(((colour - background) * contrast).sum(2) / np.maximum(power, 1e-4), 0, 1)
    # Dark hair on a dark book gives colour nothing to work with: lean on the depth outline.
    readable = cv.GaussianBlur(np.clip(power / 0.03, 0, 1), (0, 0), 2)
    outline = cv.GaussianBlur(prior.astype(np.float32), (0, 0), 1.2)
    soft = soft * readable + outline * (1 - readable)
    trust = np.clip((power - 0.015) / 0.06, 0, 1) * 0.65
    alpha = np.where(band, soft * (1 - trust) + unmixed * trust, inside.astype(np.float32))
    # Unmixing may only soften the cut, not invent subject far from it.
    alpha = np.minimum(alpha, np.clip(cv.GaussianBlur(cv.dilate(hard, disc(5)), (0, 0), 1.5) * 1.3, 0, 1))
    alpha = 0.5 * alpha + 0.5 * guided_filter(colour, alpha.astype(np.float32), 2, 1e-4)
    return np.clip((alpha - 0.03) / 0.93, 0, 1).astype(np.float32)


def roto(root):
    root = Path(root).resolve()
    manifest, _ = load_take(root)
    rig = rig_transform(manifest)
    frames, composited = root / "viewer_pack/frames", root / manifest["files"].get("composited_dir", "composited")
    composited.mkdir(parents=True, exist_ok=True)

    def one(index):
        image = cv.imread(str(frames / f"acam_original_{index:04d}.jpg"))
        if image is None:
            raise FileNotFoundError(f"acam_original_{index:04d}.jpg")
        depth, _ = register(root, manifest, index, rig)
        alpha = matte(image, depth)
        cv.imwrite(str(composited / f"matte_{index:04d}.png"), np.round(alpha * 65535).astype(np.uint16))
        cv.imwrite(str(frames / f"matte_{index:04d}.jpg"), np.round(alpha * 255).astype(np.uint8), [cv.IMWRITE_JPEG_QUALITY, 97])
        truth = cv.imread(str(root / f"ground_truth/alpha_{index:04d}.png"), cv.IMREAD_GRAYSCALE)
        if truth is None:
            return None
        truth = truth.astype(np.float32) / 255
        union = np.maximum((truth > 0.5) | (alpha > 0.5), 0).sum()
        return ((truth > 0.5) & (alpha > 0.5)).sum() / union, np.abs(truth - alpha).mean(), np.abs(truth - alpha)[(truth > 0.02) & (truth < 0.98)].mean()

    with ThreadPoolExecutor(6) as pool:
        scores = list(pool.map(one, range(manifest["frame_count"])))
    print(f"mattes: {len(scores)} frames")
    if all(scores):
        scores = np.array(scores)
        print(f"  vs ground truth: IoU mean {scores[:, 0].mean():.4f} min {scores[:, 0].min():.4f}, MAE {scores[:, 1].mean():.4f}, edge MAE {scores[:, 2].mean():.3f}")
