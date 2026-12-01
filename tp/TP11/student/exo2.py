"""Exercice 2 : un jeton fait le tour de l'anneau.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import numpy as np

from opp.exercise import StudentWork
from opp.mpi import Ring


class PassToken(StudentWork):
    """Chaque processus ajoute son rang au jeton, puis le passe au suivant."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, ring: Ring, start: int) -> int:
        """Passe le jeton et retourne sa valeur.

        :param start: la valeur de départ, que seul le processus 0 utilise.
        """
        # TODO : seul le processus 0 utilise start, la valeur de départ du jeton.
        # Un message est un tableau : token = np.array([start])
        # Retournez le jeton : celui que vous avez envoyé ou, pour le processus 0,
        # celui qu'il reçoit à la fin.
        return -1
