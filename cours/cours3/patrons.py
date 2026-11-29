"""Patrons en temps constant (MAP, GATHER, SCATTER) et patron REDUCE sur PRAM (cours 3).

Chaque patron est une classe : on la construit avec ce qui la paramètre (le
foncteur, le monoïde, le nombre de processeurs...), puis on l'applique à une
machine PRAM et à des données. Les variantes d'un même patron partagent une
interface (une classe abstraite) : un algorithme qui utilise un REDUCE ne dépend
que de cette interface, et l'on peut lui donner n'importe quelle variante.

Les versions « avec p processeurs » appliquent le théorème de Brent : chaque PE
traite un bloc de ``ceil(n/p)`` éléments, un élément par pas.
"""

from __future__ import annotations

import functools
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from cours.cours3.monoides import Monoid
from unipram import PRAM, PramArray

__all__ = [
    "BlockedMap",
    "BlockedReduce",
    "DoublingReduce",
    "Gather",
    "Map",
    "Reduce",
    "Scatter",
    "TreeReduce",
]


# ---- MAP -------------------------------------------------------------------------


@functools.cache
def _map_steps(functor: Callable[[Any], Any]) -> Any:
    def map_step(i, source, destination):
        destination[i] = functor(source[i])

    def map_block_step(q, k, block, source, destination):
        i = q * block + k
        if i < source.size:
            destination[i] = functor(source[i])

    return map_step, map_block_step


class Map:
    """MAP : ``Y[i] = f(X[i])`` pour tout ``i``, en un pas (EREW)."""

    def __init__(self, functor: Callable[[Any], Any]) -> None:
        self.functor = functor

    def apply(
        self, machine: PRAM, source: PramArray, destination: PramArray
    ) -> None:
        step, _ = _map_steps(self.functor)
        machine.parallel_for(source.size, step, source, destination)

    def __call__(
        self, machine: PRAM, values: Sequence[Any], dtype: Any = None
    ) -> list[Any]:
        source = machine.array(values, name="X")
        destination = machine.zeros(
            source.size, dtype or source.dtype, name="Y"
        )
        self.apply(machine, source, destination)
        return machine.read(destination).tolist()


class BlockedMap(Map):
    """MAP avec ``p`` processeurs : ``ceil(n/p)`` pas, chaque PE traite
    un bloc."""

    def __init__(
        self, functor: Callable[[Any], Any], processors: int
    ) -> None:
        super().__init__(functor)
        self.processors = processors

    def apply(
        self, machine: PRAM, source: PramArray, destination: PramArray
    ) -> None:
        _, step = _map_steps(self.functor)
        block = -(-source.size // self.processors)
        for k in range(block):
            machine.parallel_for(
                self.processors, step, k, block, source, destination
            )


# ---- GATHER et SCATTER --------------------------------------------------------------


def gather_step(i, source, index, destination):
    destination[i] = source[index[i]]


def scatter_step(i, source, index, destination):
    destination[index[i]] = source[i]


class Gather:
    """GATHER : ``Y[i] = X[index[i]]``. Concurrent en lecture si
    ``index`` a des doublons."""

    def __call__(
        self, machine: PRAM, values: Sequence[Any], index: Sequence[int]
    ) -> list[Any]:
        source = machine.array(values, name="X")
        where = machine.array(index, np.int32, name="index")
        destination = machine.zeros(where.size, source.dtype, name="Y")
        machine.parallel_for(
            where.size, gather_step, source, where, destination
        )
        return machine.read(destination).tolist()


class Scatter:
    """SCATTER : ``Y[index[i]] = X[i]``. Concurrent en écriture si
    ``index`` a des doublons."""

    def __call__(
        self,
        machine: PRAM,
        values: Sequence[Any],
        index: Sequence[int],
        size: int | None = None,
    ) -> list[Any]:
        source = machine.array(values, name="X")
        where = machine.array(index, np.int32, name="index")
        destination = machine.zeros(
            size or source.size, source.dtype, name="Y"
        )
        machine.parallel_for(
            source.size, scatter_step, source, where, destination
        )
        return machine.read(destination).tolist()


# ---- REDUCE -------------------------------------------------------------------------


@functools.cache
def _reduce_steps(operation: Callable[[Any, Any], Any]) -> Any:
    def tree_step(pe, stride, values):
        i = 2 * stride * pe
        if i + stride < values.size:
            values[i] = operation(values[i], values[i + stride])

    def doubling_step(i, stride, values):
        if i + stride < values.size:
            values[i] = operation(values[i], values[i + stride])

    def block_step(q, k, block, values, partial):
        i = q * block + k
        if i < values.size:
            partial[q] = operation(partial[q], values[i])

    return tree_step, doubling_step, block_step


class Reduce(ABC):
    """Interface commune des variantes du REDUCE."""

    def __init__(self, monoid: Monoid) -> None:
        self.monoid = monoid

    @abstractmethod
    def apply(self, machine: PRAM, values: PramArray) -> PramArray:
        """Réduit ``values`` ; le résultat est dans la case 0 du tableau
        retourné."""

    def __call__(self, machine: PRAM, values: Sequence[Any]) -> Any:
        if len(values) == 0:
            return self.monoid.nil
        result = self.apply(machine, machine.array(values, name="X"))
        return machine.read(result)[0].item()


class TreeReduce(Reduce):
    """Réduction en arbre (EREW) : au pas ``k``, ``n/2^k`` PE combinent
    deux cases.

    C'est la version de la section 3.2 : travail ``n - 1``, temps
    ``log n``. Les PE actifs sont numérotés de 0 à ``n/2^k`` : on ne
    lance que ceux qui travaillent.
    """

    def apply(self, machine: PRAM, values: PramArray) -> PramArray:
        step, _, _ = _reduce_steps(self.monoid.operation)
        stride = 1
        while stride < values.size:
            machine.parallel_for(
                -(-values.size // (2 * stride)), step, stride, values
            )
            stride *= 2
        return values


class DoublingReduce(Reduce):
    """Réduction par sauts doublants (CREW), comme le maximum du cours 2.

    Tous les PE restent actifs : travail ``n log n``, mais **chaque**
    case ``i`` contient à la fin la réduction de ``X[i..n-1]`` (c'est un
    scan inverse !).
    """

    def apply(self, machine: PRAM, values: PramArray) -> PramArray:
        _, step, _ = _reduce_steps(self.monoid.operation)
        stride = 1
        while stride < values.size:
            machine.parallel_for(values.size, step, stride, values)
            stride *= 2
        return values


class BlockedReduce(Reduce):
    """Réduction avec ``p`` processeurs (section 3.3) : blocs
    séquentiels, puis arbre.

    Temps ``n/p + log p``, travail ``n + p`` : optimal dès que
    ``p <= n / log n``.
    """

    def __init__(self, monoid: Monoid, processors: int) -> None:
        super().__init__(monoid)
        self.processors = processors

    def apply(self, machine: PRAM, values: PramArray) -> PramArray:
        _, _, step = _reduce_steps(self.monoid.operation)
        p = min(self.processors, values.size)
        block = -(-values.size // p)
        partial = machine.full(
            p, self.monoid.nil, values.dtype, name="partial"
        )
        for k in range(block):
            machine.parallel_for(p, step, k, block, values, partial)
        return TreeReduce(self.monoid).apply(machine, partial)
