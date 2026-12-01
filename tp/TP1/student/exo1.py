"""Exercice 1 : lancer des threads, puis attendre leur fin.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from opp.exercise import StudentWork


class HelloThreads(StudentWork):
    """Lance des threads qui disent tous bonjour."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, nb_threads: int, greet: Callable[[int], None]) -> None:
        """Lance ``nb_threads`` threads, et attend qu'ils finissent.

        :param greet: la fonction que chaque thread appelle avec son rang.
        """
        # TODO : lancer nb_threads threads ; le thread numéro rank appelle greet(rank).
        # Puis attendre la fin de tous les threads.
        pass
