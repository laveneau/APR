"""Tris par réseaux de comparateurs-échangeurs sur PRAM (cours 3, section 7.2).

Un comparateur-échangeur range deux cases dans l'ordre. Chaque étage d'un
réseau est un pas PRAM : des comparateurs disjoints, donc EREW.

* :class:`OddEvenTranspositionSort` -- étages alternativement pairs et impairs ;
  ``n`` étages suffisent ;
* :class:`BitonicSort` -- le réseau de Batcher (1968) : ``log n (log n + 1) / 2``
  étages de ``n/2`` comparateurs.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from unipram import PRAM

__all__ = ["BitonicSort", "OddEvenTranspositionSort"]


def compare_exchange_pairs(k, parity, values):
    i = 2 * k + parity
    if i + 1 < values.size:
        if values[i] > values[i + 1]:
            values[i] = values[i + 1]
            # lit l'ancienne valeur : le pas est synchrone
            values[i + 1] = values[i]


class OddEvenTranspositionSort:
    """Tri pair-impair : ``n`` étages de ``n/2`` comparateurs (temps
    ``O(n)``, EREW).

    >>> from unipram import Model, SimulatedPRAM
    >>> sort = OddEvenTranspositionSort()
    >>> sort(SimulatedPRAM(Model.EREW), [4, 3, 2, 1])
    [1, 2, 3, 4]
    """

    def __call__(
        self, machine: PRAM, values: Sequence[int]
    ) -> list[int]:
        data = machine.array(values, name="values")
        for stage in range(data.size):
            machine.parallel_for(
                data.size // 2, compare_exchange_pairs, stage % 2, data
            )
        return machine.read(data).tolist()


def bitonic_stage(i, block, distance, values):
    partner = i ^ distance  # l'autre case du comparateur
    if partner > i:
        # sens du tri de la séquence bitonique
        ascending = (i & block) == 0
        if (ascending and values[i] > values[partner]) or (
            not ascending and values[i] < values[partner]
        ):
            values[i] = values[partner]
            values[partner] = values[i]


class BitonicSort:
    """Tri bitonique de Batcher. La taille est complétée jusqu'à une
    puissance de 2.

    >>> from unipram import Model, SimulatedPRAM
    >>> machine = SimulatedPRAM(Model.EREW)
    >>> BitonicSort()(machine, [5, 1, 4, 8, 2, 7, 3, 6])
    [1, 2, 3, 4, 5, 6, 7, 8]
    >>> machine.steps   # log n (log n + 1) / 2 étages, avec log n = 3
    6
    """

    def __call__(
        self, machine: PRAM, values: Sequence[int]
    ) -> list[int]:
        keys = np.asarray(values, np.int32)
        size = 1
        while size < keys.size:
            size *= 2
        padding = np.full(
            size - keys.size, np.iinfo(np.int32).max, np.int32
        )
        data = machine.array(
            np.concatenate([keys, padding]), name="values"
        )
        block = 2
        while block <= size:
            distance = block // 2
            while distance >= 1:
                machine.parallel_for(
                    size, bitonic_stage, block, distance, data
                )
                distance //= 2
            block *= 2
        return machine.read(data)[: keys.size].tolist()
