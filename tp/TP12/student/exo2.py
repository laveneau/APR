"""Exercice 2 : produit matrice-vecteur, après avoir rassemblé X.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import numpy as np

from opp.exercise import StudentWork
from opp.mpi import Ring


class GatherProduct(StudentWork):
    """Rassemble tout X, puis fait un seul produit."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, ring: Ring, rows: np.ndarray, x_block: np.ndarray) -> np.ndarray:
        """Le bloc de Y = A X de ce processus.

        :param rows: les lignes de A de ce processus.
        :param x_block: son bloc de X.
        """
        # TODO : chaque processus a une partie de X, et les blocs font le tour de l'anneau.
        # Rangez chaque bloc reçu à sa place, puis calculez rows @ x.
        raise NotImplementedError
