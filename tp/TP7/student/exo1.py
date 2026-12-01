"""Exercice 1 : la réduction du cours, avec 1024 threads par bloc.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
Écrivez aussi la méthode __call__ de SegmentReduce (fichier segment_reduce.py).
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from opp.exercise import StudentWork
from opp.gpu import device_function
from student.segment_reduce import SegmentReduce


class TreeReduce(SegmentReduce):
    """Un thread par valeur : la réduction du cours."""

    @staticmethod
    @cache
    def kernel(functor, dtype):
        """Le noyau, pour ce foncteur et ce type de valeurs."""
        op = device_function(functor)

        # TODO : écrire puis retourner le noyau, de paramètres (source, result)
        # Mémoire partagée : shared = gpu.shared.array(0, dtype)
        raise NotImplementedError


class TreeReduceWork(StudentWork):
    """Le travail de l'exercice 1, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, functor, source, result, threads) -> None:
        """Utilise le patron, avec ``threads`` threads par bloc."""
        TreeReduce(functor, threads)(source, result)
