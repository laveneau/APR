"""Exercice 5 : (bonus) un SCAN par warp, puis la fusion des warps.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from opp.exercise import StudentWork
from opp.gpu import device_function
from student.block_scan import BlockScan


class WarpScan(BlockScan):
    """Chaque warp fait son SCAN, puis on ajoute les totaux des warps précédents."""

    @staticmethod
    @cache
    def kernel(functor, dtype):
        """Le SCAN de chaque bloc, qui range aussi son total dans ``totals``."""
        op = device_function(functor)

        # TODO : écrire puis retourner le noyau, de paramètres (source, result, totals)
        # Mémoire partagée : shared = gpu.shared.array(0, dtype)
        raise NotImplementedError


class WarpScanWork(StudentWork):
    """Le travail de l'exercice 5, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, functor, source, result, threads) -> None:
        """Utilise le patron, avec ``threads`` threads par bloc."""
        WarpScan(functor, threads)(source, result)
