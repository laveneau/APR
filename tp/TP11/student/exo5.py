"""Exercice 5 : calculer pi avec tous les processus.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from opp.exercise import StudentWork
from opp.mpi import Ring


class PiOnRing(StudentWork):
    """Additionne les sommes partielles le long de l'anneau."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, ring: Ring, terms: int,
                 partial_sum: Callable[[int, int, int], float]) -> float | None:
        """Le total pour le dernier processus, et ``None`` pour les autres.

        :param partial_sum: ``partial_sum(start, stop, terms)`` additionne les termes
            ``start`` à ``stop - 1``.
        """
        # TODO : partial_sum(start, stop, terms) additionne les termes start à stop - 1.
        # Une somme voyage dans un tableau de réels : np.array([somme]).
        # Le dernier processus retourne le total, et les autres retournent None.
        return None
