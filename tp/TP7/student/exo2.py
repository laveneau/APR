"""Exercice 2 : moins de threads, chacun avec des valeurs consécutives.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from opp.exercise import StudentWork
from opp.gpu import device_function
from segments import SEGMENT
from student.segment_reduce import SegmentReduce


class ConsecutiveReduce(SegmentReduce):
    """Chaque thread réduit d'abord des valeurs consécutives : l'ordre est respecté."""

    @staticmethod
    @cache
    def kernel(functor, dtype):
        """Le noyau, pour ce foncteur et ce type de valeurs."""
        op = device_function(functor)

        # TODO : écrire puis retourner le noyau, de paramètres (source, result)
        # Mémoire partagée : shared = gpu.shared.array(0, dtype)
        raise NotImplementedError


class ConsecutiveReduceWork(StudentWork):
    """Le travail de l'exercice 2, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, functor, source, result, threads) -> None:
        """Utilise le patron, avec ``threads`` threads par bloc."""
        ConsecutiveReduce(functor, threads)(source, result)
