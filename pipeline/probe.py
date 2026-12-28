"""Turn a rendered white-ball light probe into key / fill / rim / ambient lights."""
import numpy as np
from scipy.optimize import nnls

LUMA = np.array([0.2126, 0.7152, 0.0722])


def directions(count=240):
    index = np.arange(count) + 0.5
    height, turn = 1 - 2 * index / count, np.pi * (1 + 5**0.5) * index
    level = np.sqrt(1 - height**2)
    return np.stack([level * np.cos(turn), height, level * np.sin(turn)], 1)


def fit_probe(normals, radiance):
    """Solve ball(n) = ambient + sum(light * max(0, n.l)), then cluster the lights.

    Directions are in the set frame (+X camera right, +Y up, +Z towards the camera)."""
    candidates = directions()
    basis = np.hstack([np.maximum(normals @ candidates.T, 0), np.ones((len(normals), 1))])
    # One solve on luminance fixes the directions; colour is then solved on that support.
    support = nnls(basis, radiance @ LUMA)[0] > 1e-6
    support[-1] = True
    weights = np.zeros((len(candidates) + 1, 3))
    for channel in range(3):
        weights[support, channel] = nnls(basis[:, support], radiance[:, channel])[0]
    lights, ambient = weights[:-1], weights[-1]
    free = np.ones(len(lights), bool)

    def take(allowed, spread):
        power = lights @ LUMA * free * allowed
        if power.max() <= 0:
            return None
        near = candidates @ candidates.T > np.cos(np.radians(spread))
        cluster = near[np.argmax(near @ power)] & free & allowed
        strength = lights[cluster] @ LUMA
        direction = strength @ candidates[cluster]
        free[cluster] = False
        return direction / np.linalg.norm(direction), lights[cluster].sum(0)

    dark = (np.array([0.0, 1.0, 0.0]), np.zeros(3))
    key = take(candidates[:, 2] > 0.05, 50) or dark
    rim = take((candidates[:, 2] < -0.15) & (candidates[:, 1] > -0.1), 50) or dark
    fill = take((candidates[:, 2] > -0.35) & (candidates @ key[0] < 0.6), 75) or dark
    # Whatever is left arrives from everywhere; a cosine lobe averages 1/4 over the sphere.
    ambient = ambient + lights[free].sum(0) / 4
    rounded = lambda values: np.round(values, 5).tolist()
    return dict(key_dir=rounded(key[0]), key_rgb=rounded(key[1]), fill_dir=rounded(fill[0]), fill_rgb=rounded(fill[1]),
                rim_dir=rounded(rim[0]), rim_rgb=rounded(rim[1]), ambient_rgb=rounded(ambient))
