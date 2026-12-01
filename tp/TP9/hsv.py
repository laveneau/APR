"""Les couleurs HSV : teinte (H), saturation (S) et valeur (V).

Pour un pixel RGB, H est un réel entre 0 et 360 (360 exclu), S un réel entre 0 et 1,
et V un entier entre 0 et 255 : la plus grande des trois composantes.

Les fonctions ``hue``, ``saturation`` et ``hsv_to_rgb`` s'utilisent dans un noyau.
Celles dont le nom commence par ``numpy_`` font le même calcul avec NumPy.
"""

from __future__ import annotations

import numpy as np
import unigpu as gpu


@gpu.jit(device=True)
def hue(r, g, b):
    """La teinte H (0 pour un gris)."""
    high = max(r, max(g, b))
    delta = high - min(r, min(g, b))
    if delta == 0:
        return np.float32(0)
    if high == r:
        turn = 360 if g < b else 0
        return np.float32(60) * np.float32(g - b) / np.float32(delta) + np.float32(turn)
    if high == g:
        return np.float32(60) * np.float32(b - r) / np.float32(delta) + np.float32(120)
    return np.float32(60) * np.float32(r - g) / np.float32(delta) + np.float32(240)


@gpu.jit(device=True)
def saturation(r, g, b):
    """La saturation S (0 pour un gris)."""
    high = max(r, max(g, b))
    if high == 0:
        return np.float32(0)
    return np.float32(high - min(r, min(g, b))) / np.float32(high)


@gpu.jit(device=True)
def rgb_channel(h, s, v, shift):
    """Le rouge (``shift`` = 5), le vert (3) ou le bleu (1), arrondi."""
    k = h / np.float32(60) + np.float32(shift)
    if k >= np.float32(6):
        k -= np.float32(6)
    ramp = max(np.float32(0), min(np.float32(1), min(k, np.float32(4) - k)))
    return int(np.float32(v) * (np.float32(1) - s * ramp) + np.float32(0.5))


@gpu.jit(device=True)
def hsv_to_rgb(h, s, v):
    """Le pixel RGB, dans un entier ; V peut être un entier ou un réel."""
    return (rgb_channel(h, s, v, 5) | (rgb_channel(h, s, v, 3) << 8)
            | (rgb_channel(h, s, v, 1) << 16))


def numpy_split(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Les tableaux H, S et V d'un tableau de pixels."""
    r, g, b = ((pixels >> shift) & 255 for shift in (0, 8, 16))
    high = np.maximum(r, np.maximum(g, b))
    delta = high - np.minimum(r, np.minimum(g, b))
    divisor = np.maximum(delta, 1)
    h = np.select([high == r, high == g],
                  [60 * (g - b) / divisor + 360 * (g < b), 60 * (b - r) / divisor + 120],
                  60 * (r - g) / divisor + 240)
    return (h.astype(np.float32), (delta / np.maximum(high, 1)).astype(np.float32),
            high.astype(np.int32))


def numpy_merge(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Le tableau de pixels qui correspond à H, S et V."""
    pixels = np.zeros(h.size, np.int32)
    for position, shift in ((0, 5), (8, 3), (16, 1)):
        k = (h / 60 + shift) % 6
        channel = v * (1 - s * np.clip(np.minimum(k, 4 - k), 0, 1))
        pixels |= np.floor(channel + 0.5).astype(np.int32) << position
    return pixels
