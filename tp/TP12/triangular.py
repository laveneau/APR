"""La résolution d'un système triangulaire inférieur par un seul processus."""

from __future__ import annotations

import numpy as np


def solve_lower(matrix: np.ndarray, b: np.ndarray) -> np.ndarray:
    """La solution ``x`` de ``matrix @ x = b``, par substitution."""
    x = np.empty_like(b)
    for i in range(len(b)):
        x[i] = (b[i] - matrix[i, :i] @ x[:i]) / matrix[i, i]
    return x
