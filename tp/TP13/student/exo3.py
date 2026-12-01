"""Exercice 3 : échange des blocs (i, j) et (j, i).

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import numpy as np

from opp.exercise import StudentWork
from opp.mpi import Torus


class TransposeBlocks(StudentWork):
    """Échange les blocs, en passant par la diagonale."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, torus: Torus, block: np.ndarray) -> np.ndarray:
        """Le bloc du processus P(j, i), pour le processus P(i, j)."""
        # TODO : rassemblez les blocs de la ligne i dans le processus P(i, i), qui
        # les distribue ensuite sur la colonne i. Utilisez seulement send et recv,
        # sur torus.row_ring et torus.column_ring. Retournez le bloc reçu.
        raise NotImplementedError
