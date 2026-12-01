"""Exercice 4 : pi, avec un moniteur qui stocke le résultat.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from opp.exercise import StudentWork


class ResultMonitor:
    """Un résultat partagé : chaque accès se fait en section critique."""

    def __init__(self) -> None:
        pass  # TODO

    def add(self, value: float) -> None:
        """Ajoute ``value`` au résultat."""
        pass  # TODO

    def get(self) -> float:
        """Retourne le résultat."""
        return 0.0  # TODO


class PiWithMonitor(StudentWork):
    """Calcule pi : un moniteur protège le total commun."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def create_monitor(self) -> ResultMonitor:
        """Crée le moniteur ; les tests l'essaient aussi tout seul."""
        return ResultMonitor()

    def __call__(self, nb_threads: int, nb_terms: int,
                 partial_sum: Callable[[int, int, int], float]) -> float:
        """Retourne pi, calculé par ``nb_threads`` threads.

        :param nb_terms: le nombre de termes, pour tous les threads ensemble.
        :param partial_sum: la part d'un thread, selon son rang, ``nb_threads``
            et ``nb_terms``.
        """
        monitor = self.create_monitor()
        # TODO : chaque thread ajoute son résultat au moniteur (aucun verrou ici !)
        return monitor.get()
