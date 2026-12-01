"""Exercice 6 : produit de matrices de Fox.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import numpy as np

from grid_patterns import Broadcast, Rotate
from opp.exercise import StudentWork
from opp.mpi import Torus


class FoxProduct(StudentWork):
    """À chaque étape, la diffusion d'une diagonale de A et une rotation de B."""

    def __init__(self, broadcast: Broadcast, rotate: Rotate) -> None:
        self.broadcast = broadcast
        self.rotate = rotate

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, torus: Torus, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Le bloc de C = A B de ce processus, à partir de ses blocs de A et B."""
        # TODO : à l'étape k, qui diffuse son bloc de A sur la ligne i ? Utilisez
        # self.broadcast et self.rotate. La dernière rotation de B est inutile.
        raise NotImplementedError
