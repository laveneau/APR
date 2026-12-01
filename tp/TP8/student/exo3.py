"""Exercice 3 : PARTITION, avec un seul SCAN.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from opp.exercise import StudentWork
from opp.gpu import Pattern, nb_blocks
from student.sum_scan import sum_scan


class Partition(Pattern):
    """Range les valeurs marquées 1, puis celles marquées 0, sans changer leur ordre.

    ``scan(source, result)`` calcule le SCAN inclusif de ``source`` avec l'addition.
    """

    def __init__(self, scan, threads) -> None:
        super().__init__(threads)
        self.scan = scan

    @staticmethod
    @cache
    def kernel():
        """Le noyau qui déplace chaque valeur de ``source`` vers ``result``."""
        # TODO : écrire puis retourner le noyau qui déplace les valeurs, de
        # paramètres (source, flags, counts, result)
        raise NotImplementedError

    def __call__(self, source, flags, result) -> None:
        """Range les valeurs de ``source`` dans ``result``.

        :param flags: la marque de chaque valeur, 0 ou 1.
        """
        counts = gpu.device_array_like(flags)
        # TODO : calculer counts avec self.scan, puis lancer le noyau, avec
        # nb_blocks(source.size, self.threads) blocs


class PartitionWork(StudentWork):
    """Le travail de l'exercice 3, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, source, flags, result, threads) -> None:
        """Utilise le patron, avec le SCAN choisi dans ``sum_scan.py``."""
        Partition(sum_scan(threads), threads)(source, flags, result)
