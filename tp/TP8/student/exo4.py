"""Exercice 4 : le tri par base, avec PARTITION.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import unigpu as gpu

from opp.exercise import StudentWork
from opp.gpu import Pattern, nb_blocks
from student.exo3 import Partition
from student.sum_scan import sum_scan

NB_BITS = 32


class RadixSort(Pattern):
    """Trie des entiers non signés de 32 bits ; ``source`` n'est pas modifié."""

    def __init__(self, partition, threads) -> None:
        super().__init__(threads)
        self.partition = partition

    @staticmethod
    @cache
    def kernel():
        """Le noyau qui calcule les marques pour un bit des clés."""
        # TODO : écrire puis retourner le noyau qui calcule les marques, de
        # paramètres (source, flags, bit)
        raise NotImplementedError

    def __call__(self, source, result) -> None:
        """Écrit dans ``result`` les clés triées."""
        mark_zeros = self.kernel()
        blocks = nb_blocks(source.size, self.threads)
        flags = gpu.device_array(source.size, np.int32)
        other = gpu.device_array_like(source)
        # TODO : une passe par bit, avec mark_zeros puis self.partition. La
        # dernière passe doit écrire dans result. Ne modifiez pas source.


class RadixSortWork(StudentWork):
    """Le travail de l'exercice 4, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, source, result, threads) -> None:
        """Utilise le patron, avec votre ``Partition``."""
        RadixSort(Partition(sum_scan(threads), threads), threads)(source, result)
