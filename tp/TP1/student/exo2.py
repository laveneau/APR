"""Exercice 2 : pi, avec une case de résultat par thread.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from opp.exercise import StudentWork


class PiWithCells(StudentWork):
    """Calcule pi : chaque thread a une case pour son résultat."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, nb_threads: int, nb_terms: int,
                 partial_sum: Callable[[int, int, int], float]) -> float:
        """Retourne pi, calculé par ``nb_threads`` threads.

        :param nb_terms: le nombre de termes, pour tous les threads ensemble.
        :param partial_sum: la part d'un thread, selon son rang, ``nb_threads``
            et ``nb_terms``.
        """
        # TODO : le thread rank range partial_sum(rank, nb_threads, nb_terms) dans sa case.
        # À la fin, le thread principal additionne les cases.
        return 0.0
