"""Exercice 3 : diffusion simple.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import numpy as np

from opp.exercise import StudentWork
from opp.mpi import Ring


class SimpleBroadcast(StudentWork):
    """Remplit ``buffer`` avec le message du processus ``root``."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, ring: Ring, root: int, buffer: np.ndarray) -> None:
        """Transmet tout le message de voisin en voisin.

        :param root: le processus dont ``buffer`` contient déjà le message.
        """
        # TODO : buffer contient le message chez root. Remplissez celui des autres.
        # Attention : le dernier processus ne renvoie rien à root.
        raise NotImplementedError
