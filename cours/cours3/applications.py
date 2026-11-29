"""Applications du SCAN (cours 3, section 4.3) : « le SCAN est le couteau suisse ».

Quatre problèmes qui semblent séquentiels, résolus en ``O(log n)`` par un scan,
à condition de trouver la bonne opération associative :

* :func:`linear_recurrence` -- ``x[i] = a[i] x[i-1] + b[i]`` (lissage
  exponentiel, intérêts composés...) : on compose des fonctions affines ;
* :func:`add_binary` -- addition de deux grands nombres binaires, avec
  anticipation de la retenue (*carry lookahead*), comme dans un additionneur ;
* :func:`bracket_depths` -- profondeur d'imbrication des parenthèses, et
  vérification d'une expression bien parenthésée ;
* :func:`visible_points` -- ligne de vue sur un relief : un point est visible
  si sa pente dépasse celle de tous les points plus proches (scan de max).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from cours.cours3.monoides import (
    ADDITION,
    CARRY,
    GENERATE,
    KILL,
    MAXIMUM,
    MINIMUM,
    PROPAGATE,
)
from cours.cours3.patrons import TreeReduce
from cours.cours3.scans import FusedScan, Scan, ShiftedExclusiveScan
from unipram import PRAM

__all__ = [
    "add_binary",
    "bracket_depths",
    "is_well_formed",
    "linear_recurrence",
    "visible_points",
]


# ---- récurrence linéaire : scan de fonctions affines ----------------------------


def compose_affine(i, jump, a, b):
    # f[i+j] ← f[i+j] ∘ f[i], avec f(x) = a x + b : a2 (a1 x + b1) + b2
    a[i + jump] = a[i + jump] * a[i]
    # ancienne valeur de a[i+j] (pas synchrone)
    b[i + jump] = a[i + jump] * b[i] + b[i + jump]


def linear_recurrence(
    machine: PRAM, a: Sequence[float], b: Sequence[float]
) -> list[float]:
    """``x[i] = a[i] x[i-1] + b[i]``, avec ``x[-1] = 0``.

    Chaque ``x[i]`` est la composée des fonctions affines
    ``f_0, ..., f_i`` appliquée à 0. La composition est associative (pas
    commutative) : c'est un scan inclusif sur les couples ``(a, b)``, en
    ``log n`` pas (CREW).

    >>> from unipram import Model, SimulatedPRAM
    >>> machine = SimulatedPRAM(Model.CREW)
    >>> linear_recurrence(machine, [2, 2, 2, 2], [1, 1, 1, 1])
    [1.0, 3.0, 7.0, 15.0]
    """
    coefficient = machine.array(a, np.float32, name="a")
    constant = machine.array(b, np.float32, name="b")
    jump = 1
    while jump < coefficient.size:
        machine.parallel_for(
            coefficient.size - jump,
            compose_affine,
            jump,
            coefficient,
            constant,
        )
        jump *= 2
    return machine.read(constant).tolist()


# ---- addition binaire avec anticipation de la retenue ------------------------------


def carry_state(i, a, b, state):
    if a[i] == 1 and b[i] == 1:
        # 1 + 1 : une retenue sort, quoi qu'il arrive
        state[i] = GENERATE
    elif a[i] == 0 and b[i] == 0:
        state[i] = KILL  # 0 + 0 : aucune retenue ne sort
    else:
        state[i] = PROPAGATE  # 0 + 1 : la retenue reçue ressort


def sum_bit(i, a, b, state, result):
    carry_in = 0
    if i > 0:
        if state[i - 1] == GENERATE:
            carry_in = 1
    if i < a.size:
        result[i] = (a[i] + b[i] + carry_in) % 2
    else:
        result[i] = carry_in  # dernier bit : la retenue sortante


def add_binary(
    machine: PRAM,
    a: Sequence[int],
    b: Sequence[int],
    scan: Scan | None = None,
) -> list[int]:
    """Somme de deux nombres binaires de ``n`` bits (bit de poids faible
    en premier).

    La retenue qui sort de la position ``i`` ne dépend que de l'état des
    positions ``0..i`` : c'est un scan avec
    l'opération :func:`~cours.cours3.monoides.carry`. Un additionneur à
    propagation de retenue fait ``n`` étapes ; celui-ci, ``log n``.

    >>> from unipram import Model, SimulatedPRAM
    >>> machine = SimulatedPRAM(Model.CREW)
    >>> add_binary(machine, [1, 1, 0, 1], [1, 0, 1, 1])  # 11 + 13
    [0, 0, 0, 1, 1]
    """
    if len(a) != len(b):
        raise ValueError(
            "les deux nombres doivent avoir le même nombre de bits"
        )
    left = machine.array(a, np.int32, name="a")
    right = machine.array(b, np.int32, name="b")
    state = machine.zeros(left.size, name="state")
    machine.parallel_for(left.size, carry_state, left, right, state)
    state = (scan or FusedScan(CARRY)).apply(machine, state)
    result = machine.zeros(left.size + 1, name="sum")
    machine.parallel_for(
        left.size + 1, sum_bit, left, right, state, result
    )
    return machine.read(result).tolist()


# ---- parenthèses -------------------------------------------------------------------


def bracket_depths(
    machine: PRAM, text: str, scan: Scan | None = None
) -> list[int]:
    """Profondeur après chaque caractère : scan de +1 (``(``) et -1
    (``)``).

    >>> from unipram import Model, SimulatedPRAM
    >>> bracket_depths(SimulatedPRAM(Model.CREW), "(()())")
    [1, 2, 1, 2, 1, 0]
    """
    steps = [1 if c == "(" else -1 if c == ")" else 0 for c in text]
    return (scan or FusedScan(ADDITION))(machine, steps, np.int32)


def is_well_formed(machine: PRAM, text: str) -> bool:
    """Bien parenthésé : la profondeur ne devient jamais négative et
    finit à 0.

    >>> from unipram import Model, SimulatedPRAM
    >>> is_well_formed(SimulatedPRAM(Model.CREW), "(a(b)c)")
    True
    >>> is_well_formed(SimulatedPRAM(Model.CREW), "())(")
    False
    """
    depths = bracket_depths(machine, text)
    return not depths or (
        TreeReduce(MINIMUM)(machine, depths) >= 0 and depths[-1] == 0
    )


# ---- ligne de vue -------------------------------------------------------------------


def slope(i, height, altitudes, slopes):
    slopes[i] = (altitudes[i] - height) / (i + 1)


def visible_if_steeper(i, slopes, best_before, visible):
    visible[i] = 1 if slopes[i] > best_before[i] else 0


def visible_points(
    machine: PRAM, altitudes: Sequence[float], height: float
) -> list[int]:
    """Points visibles depuis un observateur à l'altitude ``height``,
    placé avant le point 0.

    Le point ``i`` (à la distance ``i+1``) est visible si sa pente est
    plus forte que celle de tous les points plus proches : MAP, scan
    exclusif de maximum, MAP.

    >>> from unipram import Model, SimulatedPRAM
    >>> visible_points(SimulatedPRAM(Model.CREW), [1, 3, 2, 7, 4, 12], 0)
    [1, 1, 0, 1, 0, 1]
    """
    relief = machine.array(altitudes, np.float32, name="altitudes")
    slopes = machine.zeros(relief.size, np.float32, name="slopes")
    machine.parallel_for(
        relief.size, slope, float(height), relief, slopes
    )
    best = machine.zeros(relief.size, np.float32, name="best")
    machine.parallel_for(relief.size, _copy, slopes, best)
    best = ShiftedExclusiveScan(FusedScan(MAXIMUM)).apply(machine, best)
    visible = machine.zeros(relief.size, name="visible")
    machine.parallel_for(
        relief.size, visible_if_steeper, slopes, best, visible
    )
    return machine.read(visible).tolist()


def _copy(i, source, destination):
    destination[i] = source[i]
