"""Patrons segmentés : SEGMENTED SCAN et SEGMENTED REDUCE (cours 3, section 6).

Les données sont découpées en segments contigus, décrits par un tableau ``S``
de numéros de segment (croissants). L'opération ne s'applique qu'entre deux
valeurs du même segment.

**Remarque sur le modèle.** Dans la version du cours, le test
``S[i] = S[i+j]`` du PE ``i`` lit la case ``S[i+j]``, que le PE ``i+j`` lit aussi
(c'est son ``S[i]``) : cette version est CREW, pas EREW (le simulateur le
montre, voir les tests). :class:`SegmentedScan` est la version EREW : le numéro
du segment voisin est d'abord copié dans un tableau ``Snext``, au même pas que
``aux``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np

from cours.cours3.monoides import ADDITION, Monoid
from cours.cours3.scans import (
    ExclusiveScan,
    HillisSteeleScan,
    ShiftedExclusiveScan,
)
from unipram import PRAM, PramArray

__all__ = ["CourseSegmentedScan", "SegmentedReduce", "SegmentedScan"]


@functools.cache
def _steps(operation: Callable[[Any, Any], Any]) -> SimpleNamespace:
    # -- version du cours (CREW)
    def course_copy(i, jump, y, s, aux):
        if s[i] == s[i + jump]:
            aux[i] = y[i]

    def course_combine(i, jump, y, s, aux):
        if s[i] == s[i + jump]:
            aux[i] = operation(aux[i], y[i + jump])

    def course_write(i, jump, y, s, aux):
        if s[i] == s[i + jump]:
            y[i + jump] = aux[i]

    # -- version EREW : chaque case n'est lue que par un PE à chaque pas
    def read_neighbour(i, jump, y, s, aux, s_next):
        aux[i] = y[i]
        s_next[i] = s[i + jump]

    def combine_if_same(i, jump, y, s, aux, s_next):
        if s[i] == s_next[i]:
            aux[i] = operation(aux[i], y[i + jump])

    def write_if_same(i, jump, y, s, aux, s_next):
        if s[i] == s_next[i]:
            y[i + jump] = aux[i]

    return SimpleNamespace(
        **{
            name: value
            for name, value in locals().items()
            if callable(value) and name != "operation"
        }
    )


class SegmentedScan:
    """SCAN inclusif par segment, EREW, en ``3 log n`` pas."""

    def __init__(self, monoid: Monoid) -> None:
        self.monoid = monoid
        self.steps = _steps(monoid.operation)

    def apply(
        self, machine: PRAM, data: PramArray, segments: PramArray
    ) -> PramArray:
        aux = machine.zeros(data.size, data.dtype, name="aux")
        s_next = machine.zeros(data.size, segments.dtype, name="Snext")
        jump = 1
        while jump < data.size:
            for step in (
                self.steps.read_neighbour,
                self.steps.combine_if_same,
                self.steps.write_if_same,
            ):
                machine.parallel_for(
                    data.size - jump,
                    step,
                    jump,
                    data,
                    segments,
                    aux,
                    s_next,
                )
            jump *= 2
        return data

    def __call__(
        self,
        machine: PRAM,
        values: Sequence[Any],
        segments: Sequence[int],
    ) -> list[Any]:
        data = machine.array(values, name="Y")
        self.apply(
            machine, data, machine.array(segments, np.int32, name="S")
        )
        return machine.read(data).tolist()


class CourseSegmentedScan(SegmentedScan):
    """La version du cours, telle qu'elle est écrite : CREW (voir la
    remarque du module)."""

    def apply(
        self, machine: PRAM, data: PramArray, segments: PramArray
    ) -> PramArray:
        aux = machine.zeros(data.size, data.dtype, name="aux")
        jump = 1
        while jump < data.size:
            for step in (
                self.steps.course_copy,
                self.steps.course_combine,
                self.steps.course_write,
            ):
                machine.parallel_for(
                    data.size - jump, step, jump, data, segments, aux
                )
            jump *= 2
        return data


# ---- SEGMENTED REDUCE -------------------------------------------------------------


def copy_next_segment(i, s, s_next):
    s_next[i] = s[i + 1]


def segment_end(i, s, s_next, end):
    if i == s.size - 1:
        end[i] = 1  # la dernière valeur termine toujours un segment
    elif s[i] != s_next[i]:
        end[i] = 1
    else:
        end[i] = 0


def copy_step(i, source, destination):
    destination[i] = source[i]


def scatter_if(i, flags, positions, source, destination):
    if flags[i] != 0:
        destination[positions[i]] = source[i]


class SegmentedReduce:
    """Une réduction par segment, en quatre patrons (section 6.2).

    1. SEGMENTED SCAN inclusif : la dernière case de chaque segment
       contient sa réduction ;
    2. MAP : la « dérivée à droite » ``D[i] = 1`` si ``i`` termine un
       segment ;
    3. SCAN exclusif de ``D`` : la position de chaque résultat ;
    4. SCATTER_IF des fins de segment.

    Les deux dernières étapes forment un COMPACT.
    """

    def __init__(
        self, monoid: Monoid, positions_scan: ExclusiveScan | None = None
    ) -> None:
        self.segmented_scan = SegmentedScan(monoid)
        self.positions_scan = positions_scan or ShiftedExclusiveScan(
            HillisSteeleScan(ADDITION)
        )

    def __call__(
        self,
        machine: PRAM,
        values: Sequence[Any],
        segments: Sequence[int],
    ) -> list[Any]:
        n = len(values)
        data = machine.array(values, name="Y")
        s = machine.array(segments, np.int32, name="S")
        self.segmented_scan.apply(machine, data, s)
        s_next = machine.zeros(n, name="Snext")
        # pas séparé : EREW
        machine.parallel_for(n - 1, copy_next_segment, s, s_next)
        end = machine.zeros(n, name="D")
        machine.parallel_for(n, segment_end, s, s_next, end)
        positions = machine.zeros(n, name="position")
        machine.parallel_for(n, copy_step, end, positions)
        positions = self.positions_scan.apply(machine, positions)
        nb_segments = int(machine.read(positions)[-1]) + 1
        result = machine.zeros(nb_segments, data.dtype, name="result")
        machine.parallel_for(n, scatter_if, end, positions, data, result)
        return machine.read(result).tolist()
