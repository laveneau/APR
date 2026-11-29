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
        pass  # TODO

    def get(self) -> float:
        return 0.0  # TODO


class PiWithMonitor(StudentWork):
    def is_implemented(self) -> bool:
        return False

    def create_monitor(self) -> ResultMonitor:
        return ResultMonitor()

    def __call__(self, nb_threads: int, nb_terms: int,
                 partial_sum: Callable[[int, int, int], float]) -> float:
        monitor = self.create_monitor()
        # TODO : chaque thread ajoute son résultat au moniteur (aucun verrou ici !)
        return monitor.get()
