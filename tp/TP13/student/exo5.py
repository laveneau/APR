"""Exercice 5 : produit de matrices de Cannon.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import numpy as np

from grid_patterns import Rotate
from opp.exercise import StudentWork
from opp.mpi import Torus


class CannonProduct(StudentWork):
    """Un alignement, puis seulement des rotations d'un cran."""

    def __init__(self, rotate: Rotate) -> None:
        self.rotate = rotate

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, torus: Torus, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Le bloc de C = A B de ce processus, à partir de ses blocs de A et B."""
        # TODO : utilisez self.rotate(anneau, bloc, crans), d'abord pour l'alignement,
        # puis entre deux produits.
        raise NotImplementedError
