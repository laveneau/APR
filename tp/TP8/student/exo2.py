"""Exercice 2 : le SCAN par blocs du cours.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from opp.exercise import StudentWork
from opp.gpu import device_function
from student.block_scan import BlockScan


class CourseScan(BlockScan):
    """Hillis et Steele dans chaque bloc, avec des barrières de bloc."""

    @staticmethod
    @cache
    def kernel(functor, dtype):
        """Le SCAN de chaque bloc, qui range aussi son total dans ``totals``."""
        op = device_function(functor)

        # TODO : écrire puis retourner le noyau, de paramètres (source, result, totals)
        # Mémoire partagée : shared = gpu.shared.array(0, dtype)
        raise NotImplementedError


class CourseScanWork(StudentWork):
    """Le travail de l'exercice 2, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, functor, source, result, threads) -> None:
        """Utilise le patron, avec ``threads`` threads par bloc."""
        CourseScan(functor, threads)(source, result)
