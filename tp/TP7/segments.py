"""Les segments d'une image : 1024 valeurs, pour un carré de 32 x 32 pixels.

Le tableau contient d'abord tous les segments de la composante rouge, puis ceux
de la verte et de la bleue. Le segment ``k`` occupe les cases ``1024 * k`` à
``1024 * k + 1023``. Si la largeur ou la hauteur de l'image n'est pas un multiple
de 32, ses derniers pixels sont répétés pour compléter les carrés.
"""

from __future__ import annotations

import numpy as np

SIDE = 32              # côté d'un carré, en pixels
SEGMENT = SIDE * SIDE  # nombre de valeurs d'un segment


def to_segments(image: np.ndarray) -> np.ndarray:
    """Les segments d'une image (hauteur, largeur, 3), dans un tableau d'entiers."""
    height, width, _ = image.shape
    padding = ((0, -height % SIDE), (0, -width % SIDE), (0, 0))
    padded = np.pad(image, padding, "edge").astype(np.int32)
    rows, columns = padded.shape[0] // SIDE, padded.shape[1] // SIDE
    squares = padded.reshape(rows, SIDE, columns, SIDE, 3)
    return np.ascontiguousarray(squares.transpose(4, 0, 2, 1, 3)).ravel()


def from_segments(values: np.ndarray, height: int, width: int) -> np.ndarray:
    """L'image (hauteur, largeur, 3) dont ce sont les segments."""
    rows, columns = (height + SIDE - 1) // SIDE, (width + SIDE - 1) // SIDE
    squares = values.reshape(3, rows, columns, SIDE, SIDE)
    padded = squares.transpose(1, 3, 2, 4, 0).reshape(rows * SIDE, columns * SIDE, 3)
    return padded[:height, :width].astype(np.uint8)
