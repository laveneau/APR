"""Saut de pointeurs (*pointer jumping*) sur une liste chaînée (cours 2, section 3).

La liste est rangée dans un tableau : la case ``i`` contient une valeur et
l'indice ``next[i]`` de la case suivante, :data:`~unipram.NIL` (-1) pour la
dernière. À chaque pas, chaque PE accumule une quantité **et** saute par-dessus
son successeur : ``next[i] = next[next[i]]``. La distance qui reste à parcourir
est divisée par deux à chaque pas : ``ceil(log2 n)`` pas suffisent, quel que
soit l'ordre des cases.

Ces algorithmes sont CREW : le PE ``i`` lit ``dist[next[i]]``, que le PE
``next[i]`` lit aussi. Les écritures sont exclusives, car ``next`` est injectif
(c'est une liste, pas un graphe).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from unipram import NIL, PRAM

__all__ = [
    "distance_to_end",
    "list_from_order",
    "list_maximum",
    "list_scan",
    "rank",
]


def list_from_order(order: Sequence[int]) -> np.ndarray:
    """Tableau ``next`` de la liste qui parcourt les cases dans l'ordre
    ``order``.

    >>> list_from_order([2, 0, 1]).tolist()   # 2 -> 0 -> 1
    [1, -1, 0]
    """
    successors = np.full(len(order), NIL, np.int32)
    successors[np.asarray(order[:-1])] = np.asarray(order[1:])
    return successors


def _nb_jumps(n: int) -> int:
    return max(1, math.ceil(math.log2(n))) if n > 1 else 0


# ---- distance à la fin de la liste (section 3.2) ---------------------------------


def add_distance_and_jump(i, next_, dist):
    if next_[i] != NIL:
        dist[i] = dist[i] + dist[next_[i]]
        next_[i] = next_[next_[i]]


def distance_to_end(
    machine: PRAM, successors: Sequence[int] | np.ndarray
) -> list[int]:
    """Distance de chaque case à la fin de la liste (la dernière est à
    1).

    >>> from unipram import Model, SimulatedPRAM
    >>> distance_to_end(SimulatedPRAM(Model.CREW), [1, 2, 3, NIL])
    [4, 3, 2, 1]
    >>> successors = list_from_order([3, 1, 0, 2])
    >>> distance_to_end(SimulatedPRAM(Model.CREW), successors)
    [2, 3, 1, 4]
    """
    next_ = machine.array(successors, np.int32, name="next")
    dist = machine.full(next_.size, 1, name="dist")
    for _ in range(_nb_jumps(next_.size)):
        machine.parallel_for(
            next_.size, add_distance_and_jump, next_, dist
        )
    return machine.read(dist).tolist()


# ---- rang depuis la tête (section 3.3) ---------------------------------------------


def push_rank_and_jump(i, next_, rank_):
    if next_[i] != NIL:
        # écriture exclusive : next est injectif
        rank_[next_[i]] = rank_[next_[i]] + rank_[i]
        next_[i] = next_[next_[i]]


def rank(machine: PRAM, successors: Sequence[int]) -> list[int]:
    """Rang (position depuis la tête, à partir de 1) de chaque case.

    >>> from unipram import Model, SimulatedPRAM
    >>> rank(SimulatedPRAM(Model.CREW), [1, 2, 3, NIL])
    [1, 2, 3, 4]
    """
    next_ = machine.array(successors, np.int32, name="next")
    rank_ = machine.full(next_.size, 1, name="rank")
    for _ in range(_nb_jumps(next_.size)):
        machine.parallel_for(
            next_.size, push_rank_and_jump, next_, rank_
        )
    return machine.read(rank_).tolist()


# ---- variantes : maximum et scan sur une liste --------------------------------------


def max_and_jump(i, next_, value):
    if next_[i] != NIL:
        value[i] = max(value[i], value[next_[i]])
        next_[i] = next_[next_[i]]


def list_maximum(
    machine: PRAM, values: Sequence[int], successors: Sequence[int]
) -> int:
    """Maximum des valeurs d'une liste : chaque case reçoit le maximum de
    sa suite.

    La réponse se lit donc dans la **tête** de la liste (la case
    qu'aucune autre ne désigne), qui n'est pas forcément la case 0.

    >>> from unipram import Model, SimulatedPRAM
    >>> list_maximum(SimulatedPRAM(Model.CREW), [3, 9, 4, 1], [NIL, 0, 1, 2])
    9
    """
    targets = {s for s in successors if s != NIL}
    head = next(i for i in range(len(successors)) if i not in targets)
    next_ = machine.array(successors, np.int32, name="next")
    value = machine.array(values, name="value")
    for _ in range(_nb_jumps(next_.size)):
        machine.parallel_for(next_.size, max_and_jump, next_, value)
    return int(machine.read(value)[head])


def sum_suffix_and_jump(i, next_, value):
    if next_[i] != NIL:
        value[i] = value[i] + value[next_[i]]
        next_[i] = next_[next_[i]]


def list_scan(
    machine: PRAM, values: Sequence[int], successors: Sequence[int]
) -> list[int]:
    """Somme de chaque case jusqu'à la fin de la liste (scan
    « à rebours » sur une liste).

    ``distance_to_end`` en est le cas particulier où toutes les valeurs
    valent 1.

    >>> from unipram import Model, SimulatedPRAM
    >>> list_scan(SimulatedPRAM(Model.CREW), [5, 1, 2, 3], [1, 2, 3, NIL])
    [11, 6, 5, 3]
    """
    next_ = machine.array(successors, np.int32, name="next")
    value = machine.array(values, name="value")
    for _ in range(_nb_jumps(next_.size)):
        machine.parallel_for(
            next_.size, sum_suffix_and_jump, next_, value
        )
    return machine.read(value).tolist()
