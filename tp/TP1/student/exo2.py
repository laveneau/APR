"""Exercice 2 : pi, avec une case de résultat par thread.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from opp.exercise import StudentWork


class PiWithCells(StudentWork):
    def is_implemented(self) -> bool:
        return False

    def __call__(self, nb_threads: int, nb_terms: int,
                 partial_sum: Callable[[int, int, int], float]) -> float:
        # TODO : le thread rank range partial_sum(rank, nb_threads, nb_terms) dans sa case.
        # À la fin, le thread principal additionne les cases.
        return 0.0
