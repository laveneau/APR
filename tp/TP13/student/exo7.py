"""Exercice 7 : produit de matrices de Snyder.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import numpy as np

from grid_patterns import Reduce, Rotate, Transpose
from opp.exercise import StudentWork
from opp.mpi import Torus


class SnyderProduct(StudentWork):
    """B est transposée par blocs, puis chaque étape calcule une diagonale de C."""

    def __init__(self, transpose: Transpose, reduce: Reduce, rotate: Rotate) -> None:
        self.transpose = transpose
        self.reduce = reduce
        self.rotate = rotate

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, torus: Torus, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Le bloc de C = A B de ce processus, à partir de ses blocs de A et B."""
        # TODO : utilisez self.transpose(torus, b), puis à chaque étape self.reduce
        # sur la ligne. Son résultat est None, sauf pour le processus choisi.
        # La dernière rotation de B est inutile.
        raise NotImplementedError
