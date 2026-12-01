"""Exercice 6 : système triangulaire, avec une répartition cyclique.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import numpy as np

from opp.exercise import StudentWork
from opp.mpi import Ring
from triangular import solve_lower


class CyclicSolver(StudentWork):
    """Les blocs de ``block`` lignes sont distribués tour à tour."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, ring: Ring, rows: np.ndarray, b: np.ndarray,
                 block: int) -> np.ndarray:
        """Les valeurs de X de ce processus, où A X = B.

        :param rows: les lignes de A de ce processus.
        :param b: ses valeurs de B, à ne pas modifier.
        :param block: le nombre de lignes d'un bloc.
        """
        # TODO : le bloc k appartient au processus k % ring.size. Dans rows et dans b,
        # il commence à la ligne k // ring.size * block. Son propriétaire le résout avec
        # solve_lower, puis il fait le tour de l'anneau, sauf le dernier envoi.
        # Chacun modifie seulement ses lignes qui ne sont pas encore résolues.
        raise NotImplementedError
