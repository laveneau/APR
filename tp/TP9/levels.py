"""Les formules sur les 256 valeurs possibles de V, calculées avec NumPy.

Elles servent à vérifier vos résultats. Ce fichier contient aussi l'image utilisée
par défaut, et le dessin d'un histogramme.
"""

from __future__ import annotations

import numpy as np

from hsv import numpy_merge, numpy_split
from opp.image_exercise import synthetic_image

#: nombre de valeurs possibles pour V
LEVELS = 256


def count_levels(value: np.ndarray) -> np.ndarray:
    """L'histogramme h(l) de V."""
    return np.bincount(value, minlength=LEVELS).astype(np.uint32)


def equalization_table(histogram: np.ndarray) -> np.ndarray:
    """La table T(l) de l'égalisation (HE), pour un histogramme entier ou réel."""
    total = np.cumsum(histogram, dtype=np.float64)
    return (255 * total / total[-1]).astype(np.float32)


def blended_table(histogram: np.ndarray, strength: float) -> np.ndarray:
    """La table de la méthode AHE ; ``strength`` est λ."""
    uniform = 255 * np.arange(1, LEVELS + 1) / LEVELS
    table = (equalization_table(histogram) + strength * uniform) / (1 + strength)
    return table.astype(np.float32)


def weighted_histogram(value: np.ndarray, width: int, strength: float) -> np.ndarray:
    """L'histogramme modifié de la méthode WHE ; ``strength`` est λ."""
    index = np.arange(value.size)
    neighbour = np.where(index % width + 2 < width, index + 2, index - 2)
    variance = (value - value[neighbour]) ** 2 / 2
    histogram = np.bincount(value, minlength=LEVELS)
    sums = np.bincount(value, weights=variance, minlength=LEVELS)
    weight = sums / np.maximum(histogram, 1)
    divisor = weight + strength
    modified = ((weight * histogram + strength * value.size / LEVELS)
                / np.where(divisor > 0, divisor, 1))
    result: np.ndarray = np.where(divisor > 0, modified, histogram)
    return result


def equalize(pixels: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Les pixels obtenus en remplaçant V par T(V)."""
    h, s, v = numpy_split(pixels)
    return numpy_merge(h, s, table[v])


def dull_image(height: int, width: int) -> np.ndarray:
    """Une image peu contrastée, que l'égalisation améliore."""
    return synthetic_image(height, width) // 4 + np.uint8(90)


def bars(values: np.ndarray, height: int = 128) -> np.ndarray:
    """Une image d'une colonne par valeur : la plus grande a toute la hauteur."""
    heights = np.ceil(height * values / max(values.max(), 1e-9))
    rows = np.arange(height, 0, -1)[:, None]
    white = np.where(rows <= heights, np.uint8(255), np.uint8(0))
    return np.repeat(white[:, :, None], 3, axis=2)
