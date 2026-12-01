"""Exercice 4 : système triangulaire, calculer puis transmettre.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import numpy as np

from opp.exercise import StudentWork
from opp.mpi import Ring
from triangular import solve_lower


class SimpleSolver(StudentWork):
    """Utilise chaque bloc reçu avant de le transmettre."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, ring: Ring, rows: np.ndarray, b_block: np.ndarray) -> np.ndarray:
        """Le bloc de X de ce processus, où A X = B.

        :param rows: les lignes de A de ce processus.
        :param b_block: son bloc de B, à ne pas modifier.
        """
        # TODO : recevez les blocs de X dans l'ordre. Pour chacun, modifiez une copie
        # de b_block, puis transmettez-le. Calculez enfin votre bloc avec
        # solve_lower(matrice, b), et envoyez-le au suivant (sauf le dernier).
        raise NotImplementedError
