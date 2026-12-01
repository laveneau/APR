"""Exercice 3 : pi, avec une seule variable partagée et un verrou.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from opp.exercise import StudentWork


class PiWithLock(StudentWork):
    """Calcule pi : un verrou protège le total commun."""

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
        # TODO : chaque thread ajoute son résultat à une variable commune, en section critique.
        # Attention : le calcul de partial_sum doit rester en dehors de la section critique !
        return 0.0
