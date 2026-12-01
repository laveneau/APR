"""Les filtres, leur calcul de référence avec NumPy, et la normalisation sur GPU.

Un filtre a ``size * size`` coefficients entiers (``size`` est impair). Celui de
la colonne ``i`` et de la ligne ``j`` est ``weights[j * size + i]``. La somme
obtenue est divisée par ``2 ** shift``, avec un simple décalage.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np
import unigpu as gpu


@gpu.jit(device=True)
def to_channel(total, shift):
    """Fournie : divise ``total`` par ``2 ** shift``, et ramène le résultat dans [0, 255]."""
    if total < 0:
        return 0
    value = total >> shift
    if value > 255:
        return 255
    return value


@dataclass(frozen=True)
class Filter:
    """Un filtre de taille impaire ; la somme est divisée par ``2 ** shift``."""

    weights: np.ndarray  # tableau (size, size) : une ligne de coefficients par ligne
    shift: int

    @property
    def size(self) -> int:
        """La largeur du filtre, en pixels."""
        return self.weights.shape[0]

    @property
    def arrays(self) -> list[np.ndarray]:
        """Les tableaux à donner au noyau."""
        return [self.weights.ravel()]


@dataclass(frozen=True)
class SeparableFilter(Filter):
    """Le produit d'une colonne de coefficients par une ligne."""

    row: np.ndarray
    column: np.ndarray

    @classmethod
    def product(cls, row: np.ndarray, column: np.ndarray, shift: int) -> SeparableFilter:
        """Le filtre qui a cette ligne et cette colonne de coefficients."""
        return cls(np.outer(column, row), shift, row, column)

    @property
    def arrays(self) -> list[np.ndarray]:
        """Les coefficients des deux passes."""
        return [self.row, self.column]


def blur_row(size: int) -> np.ndarray:
    """Les coefficients du binôme : 1 2 1, puis 1 4 6 4 1... Leur somme est 2 ** (size - 1)."""
    return np.array([comb(size - 1, k) for k in range(size)], np.int32)


def separable_blur(size: int) -> SeparableFilter:
    """Un flou de cette taille, sous forme séparable."""
    return SeparableFilter.product(blur_row(size), blur_row(size), 2 * (size - 1))


def blur(size: int) -> Filter:
    """Le même flou, pour un noyau qui n'utilise pas le fait qu'il est séparable."""
    return Filter(separable_blur(size).weights, 2 * (size - 1))


FILTERS = {
    "net": Filter(np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.int32), 0),
    "contours": Filter(np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], np.int32), 0),
    "relief": Filter(np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], np.int32), 0),
}


def apply_filter(image: np.ndarray, image_filter: Filter) -> np.ndarray:
    """Le résultat attendu, pour une image ``(hauteur, largeur, 3)``."""
    (height, width, _), half = image.shape, image_filter.size // 2
    # mode="symmetric" : le pixel -1 est le pixel 0, le pixel -2 est le pixel 1...
    padded = np.pad(image.astype(np.int32), ((half, half), (half, half), (0, 0)), "symmetric")
    total = np.zeros(image.shape, np.int32)
    for (j, i), weight in np.ndenumerate(image_filter.weights):
        if weight:
            total += weight * padded[j:j + height, i:i + width]
    return np.clip(total >> image_filter.shift, 0, 255).astype(np.uint8)
