"""Exercice 3 : produit matrice-vecteur, pendant les communications.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import numpy as np

from opp.exercise import StudentWork
from opp.mpi import Ring


class RotatingProduct(StudentWork):
    """Multiplie un bloc de X pendant que les autres se déplacent."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, ring: Ring, rows: np.ndarray, x_block: np.ndarray) -> np.ndarray:
        """Le bloc de Y = A X de ce processus.

        :param rows: les lignes de A de ce processus.
        :param x_block: son bloc de X, à ne pas modifier.
        """
        # TODO : à l'étape step, calculez avec le bloc que vous envoyez.
        # De quel processus vient ce bloc ? Quelles colonnes faut-il utiliser ?
        # Ne modifiez pas x_block : faites une copie.
        raise NotImplementedError
