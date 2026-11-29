"""Patrons construits sur le SCAN : PARTITION, COMPACT et tri par base (cours 3, sections 5 et 7.1).

Ces patrons **dépendent d'une abstraction** (un :class:`~cours.cours3.scans.Scan`
ou un :class:`~cours.cours3.scans.ExclusiveScan`) et non d'une variante précise :
on choisit la variante du scan à la construction (principe d'inversion des
dépendances). Par défaut, ce sont les versions du cours.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from cours.cours3.monoides import ADDITION
from cours.cours3.scans import (
    ExclusiveScan,
    HillisSteeleScan,
    ReverseScan,
    Scan,
    ShiftedExclusiveScan,
)
from unipram import PRAM, PramArray

__all__ = ["Compact", "Partition", "RadixSort"]


def init_positions(i, predicate, head, tail):
    if predicate[i] != 0:
        head[i] = 1
        tail[i] = 0
    else:
        head[i] = 0
        tail[i] = 1


def scatter_partition(i, x, predicate, head, tail, y):
    if predicate[i] != 0:
        y[head[i]] = x[i]  # en tête, dans l'ordre
    else:
        y[y.size - tail[i]] = x[i]  # en queue, dans l'ordre aussi


class Partition:
    """PARTITION (ou SPLIT) : en tête les valeurs dont le prédicat est
    vrai, puis les autres.

    Chaque sous-ensemble garde son ordre relatif. Les positions en tête
    sont un scan exclusif du prédicat ; les positions en queue, un scan
    inverse de son complément.

    >>> from unipram import Model, SimulatedPRAM
    >>> values, even = [1, 2, 3, 4, 5, 6, 7, 8], [0, 1] * 4
    >>> Partition()(SimulatedPRAM(Model.CREW), values, even)
    [2, 4, 6, 8, 1, 3, 5, 7]
    """

    def __init__(
        self,
        head_scan: ExclusiveScan | None = None,
        tail_scan: Scan | None = None,
    ) -> None:
        self.head_scan = head_scan or ShiftedExclusiveScan(
            HillisSteeleScan(ADDITION)
        )
        self.tail_scan = tail_scan or ReverseScan(ADDITION)

    def apply(
        self, machine: PRAM, x: PramArray, predicate: PramArray
    ) -> PramArray:
        head = machine.zeros(x.size, name="headPosition")
        tail = machine.zeros(x.size, name="tailPosition")
        machine.parallel_for(
            x.size, init_positions, predicate, head, tail
        )
        head = self.head_scan.apply(machine, head)
        tail = self.tail_scan.apply(machine, tail)
        y = machine.zeros(x.size, x.dtype, name="Y")
        machine.parallel_for(
            x.size, scatter_partition, x, predicate, head, tail, y
        )
        return y

    def __call__(
        self,
        machine: PRAM,
        values: Sequence[Any],
        predicate: Sequence[int],
    ) -> list[Any]:
        y = self.apply(
            machine,
            machine.array(values, name="X"),
            machine.array(predicate, np.int32, name="predicate"),
        )
        return machine.read(y).tolist()


def copy_predicate(i, predicate, position):
    position[i] = 1 if predicate[i] != 0 else 0


def scatter_if_true(i, x, predicate, position, y):
    if predicate[i] != 0:
        y[position[i] - 1] = x[i]  # scan inclusif : décalage d'une case


class Compact:
    """COMPACT : ne garde que les valeurs dont le prédicat est vrai, dans
    l'ordre.

    >>> from unipram import Model, SimulatedPRAM
    >>> values = [1, 2, 3, 4, 5, 6, 7, 8]
    >>> prime = [0, 1, 1, 0, 1, 0, 1, 0]
    >>> Compact()(SimulatedPRAM(Model.EREW), values, prime)
    [2, 3, 5, 7]
    """

    def __init__(self, scan: Scan | None = None) -> None:
        self.scan = scan or HillisSteeleScan(ADDITION)

    def __call__(
        self,
        machine: PRAM,
        values: Sequence[Any],
        predicate: Sequence[int],
    ) -> list[Any]:
        x = machine.array(values, name="X")
        flags = machine.array(predicate, np.int32, name="predicate")
        position = machine.zeros(x.size, name="position")
        machine.parallel_for(x.size, copy_predicate, flags, position)
        position = self.scan.apply(machine, position)
        # ALLOCATE : la taille du résultat
        size = int(machine.read(position)[-1])
        y = machine.zeros(size, x.dtype, name="Y")
        machine.parallel_for(
            x.size, scatter_if_true, x, flags, position, y
        )
        return machine.read(y).tolist()


def bit_is_zero(i, bit, x, predicate):
    predicate[i] = 1 - (x[i] >> bit) % 2


class RadixSort:
    """Tri par base (*radix sort*) : une PARTITION par bit, du poids
    faible au poids fort.

    >>> from unipram import Model, SimulatedPRAM
    >>> RadixSort()(SimulatedPRAM(Model.CREW), [3, 1, 2, 0, 2, 0, 1, 3])
    [0, 0, 1, 1, 2, 2, 3, 3]
    """

    def __init__(self, partition: Partition | None = None) -> None:
        self.partition = partition or Partition()

    def __call__(
        self, machine: PRAM, values: Sequence[int]
    ) -> list[int]:
        keys = np.asarray(values, np.int32)
        if keys.size == 0:
            return []
        if keys.min() < 0:
            raise ValueError(
                "ce tri par base ne trie que des entiers positifs"
            )
        x = machine.array(keys, name="X")
        predicate = machine.zeros(x.size, name="predicate")
        for bit in range(max(1, int(keys.max()).bit_length())):
            # MAP
            machine.parallel_for(x.size, bit_is_zero, bit, x, predicate)
            # double tampon : nouveau X
            x = self.partition.apply(machine, x, predicate)
        return machine.read(x).tolist()
