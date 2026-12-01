"""Exercice 4 : une réduction pour les opérations commutatives.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from opp.exercise import StudentWork
from opp.gpu import device_function
from segments import SEGMENT
from student.segment_reduce import SegmentReduce


class CommutativeReduce(SegmentReduce):
    """La réduction, pour les opérations commutatives."""

    @staticmethod
    @cache
    def kernel(functor, dtype):
        """Le noyau, pour ce foncteur et ce type de valeurs."""
        op = device_function(functor)

        # TODO : écrire puis retourner le noyau, de paramètres (source, result)
        # Mémoire partagée : shared = gpu.shared.array(0, dtype)
        raise NotImplementedError


class CommutativeReduceWork(StudentWork):
    """Le travail de l'exercice 4, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, functor, source, result, threads) -> None:
        """Utilise le patron, avec ``threads`` threads par bloc."""
        CommutativeReduce(functor, threads)(source, result)
