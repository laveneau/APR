"""Exercice 5 : système triangulaire, transmettre puis calculer.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import numpy as np

from opp.exercise import StudentWork
from opp.mpi import Ring
from triangular import solve_lower


class ForwardingSolver(StudentWork):
    """Transmet chaque bloc reçu, et calcule pendant l'envoi."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, ring: Ring, rows: np.ndarray, b_block: np.ndarray) -> np.ndarray:
        """Le bloc de X de ce processus, où A X = B.

        :param rows: les lignes de A de ce processus.
        :param b_block: son bloc de B, à ne pas modifier.
        """
        # TODO : reprenez l'exercice 4, mais transmettez chaque bloc avant de l'utiliser,
        # avec isend. Attendez la fin de l'envoi avant de recevoir dans le même tableau.
        raise NotImplementedError
