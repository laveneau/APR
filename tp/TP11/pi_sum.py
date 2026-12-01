"""La formule du point milieu, pour calculer pi (exercice 5)."""

from __future__ import annotations

import numpy as np

#: on calcule les termes par blocs, qui tiennent dans les caches du processeur
BLOCK = 1 << 14


def midpoint_sum(start: int, stop: int, terms: int) -> float:
    """La somme des termes ``start`` à ``stop - 1``, parmi ``terms`` termes."""
    total = 0.0
    for first in range(start, stop, BLOCK):
        x = (np.arange(first, min(first + BLOCK, stop)) + 0.5) / terms
        total += float((4 / (1 + x * x)).sum())
    return total / terms
