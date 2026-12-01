"""Les indices qui mélangent les tuiles d'une image (exercices 3 et 4)."""

from __future__ import annotations

import numpy as np


def tile_map(height: int, width: int, seed: int) -> np.ndarray:
    """Une permutation des pixels qui mélange 9 tuiles (3 x 3) de l'image.

    Les lignes et les colonnes qui dépassent un multiple de 3 ne bougent pas.
    """
    index = np.arange(height * width, dtype=np.int32).reshape(height, width)
    result, h, w = index.copy(), height // 3, width // 3
    for target, source in enumerate(np.random.default_rng(seed).permutation(9)):
        (ty, tx), (sy, sx) = divmod(target, 3), divmod(int(source), 3)
        result[ty * h:(ty + 1) * h, tx * w:(tx + 1) * w] = \
            index[sy * h:(sy + 1) * h, sx * w:(sx + 1) * w]
    return result.ravel()
