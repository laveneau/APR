"""Exercice 2 : rotation des blocs d'un anneau.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import numpy as np

from opp.exercise import StudentWork
from opp.mpi import BidirRing, Direction


class RotateBlocks(StudentWork):
    """Décale les blocs de ``steps`` crans vers le processus précédent."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, ring: BidirRing, block: np.ndarray, steps: int) -> np.ndarray:
        """Le bloc obtenu après ``steps`` crans, sans modifier ``block``."""
        # TODO : à chaque cran, envoyez un bloc avec ring.isend(...,
        # direction=Direction.PREVIOUS) pendant que vous recevez le suivant.
        # Retournez le dernier bloc reçu, ou block s'il n'y a aucun cran.
        raise NotImplementedError
