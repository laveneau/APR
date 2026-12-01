"""Exercice 4 : produit de matrices, version simple.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import numpy as np

from grid_patterns import Broadcast
from opp.exercise import StudentWork
from opp.mpi import Torus


class SimpleProduct(StudentWork):
    """À chaque étape, une diffusion de A par ligne et une de B par colonne."""

    def __init__(self, broadcast: Broadcast) -> None:
        self.broadcast = broadcast

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, torus: Torus, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Le bloc de C = A B de ce processus, à partir de ses blocs de A et B."""
        # TODO : à l'étape k, utilisez self.broadcast(anneau, k, tableau), où tableau
        # contient une copie de votre bloc, ou est vide et sera rempli.
        raise NotImplementedError
