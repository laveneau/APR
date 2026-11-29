"""Parité et maximum d'un tableau sur PRAM (cours 2, sections 2.2 à 2.4).

Chaque algorithme reçoit la machine PRAM en paramètre (injection de
dépendance) : le même code s'exécute sur le simulateur, qui vérifie le modèle
de concurrence, sur des threads ou sur un GPU.

Les indices commencent à 0 (ils commencent à 1 dans le cours).

>>> from unipram import Model, SimulatedPRAM
>>> maximum_crew(SimulatedPRAM(Model.CREW), [1, 2, 3, 4, 5, 6, 7, 8])
8

Le maximum CREW lit la case ``max[i+j]`` depuis deux PE (``i`` et ``i+j``) :
il n'est pas EREW, et le simulateur le dit.

>>> maximum_crew(SimulatedPRAM(Model.EREW), [1, 2, 3, 4])
Traceback (most recent call last):
...
unipram.model.AccessViolation: EREW violé au pas 1 : la case max[1] est lue par 2 PE (0, 1)
"""

from __future__ import annotations

from collections.abc import Sequence

from unipram import PRAM

__all__ = [
    "maximum_crcw_consistent",
    "maximum_crcw_merge",
    "maximum_crew",
    "maximum_erew",
    "parity",
]


# ---- parité (section 2.2) : O(1), EREW ------------------------------------------


def parity_step(i, values, odd):
    odd[i] = values[i] % 2


def parity(machine: PRAM, values: Sequence[int]) -> list[int]:
    """``odd[i] = 1`` si ``values[i]`` est impair, 0 sinon ; un pas,
    EREW.

    >>> from unipram import Model, SimulatedPRAM
    >>> parity(SimulatedPRAM(Model.EREW), [1, 2, 3, 4])
    [1, 0, 1, 0]
    """
    data = machine.array(values, name="input")
    odd = machine.zeros(data.size, name="odd")
    machine.parallel_for(data.size, parity_step, data, odd)
    return machine.read(odd).tolist()


# ---- maximum CRCW, mode fusion (section 2.3) : O(1) ---------------------------------


def write_to_maximum(i, values, maximum):
    maximum[0] = values[i]  # n écritures simultanées, fusionnées par max


def maximum_crcw_merge(machine: PRAM, values: Sequence[int]) -> int:
    """Un seul pas : tous les PE écrivent dans la même case, fusion par
    ``max``.

    Demande une machine CRCW en mode fusion, qui n'existe que sur le
    simulateur.

    >>> from unipram import MergeWrite, Model, SimulatedPRAM
    >>> maximum_crcw_merge(SimulatedPRAM(Model.CRCW, MergeWrite(max)), [3, 9, 4])
    9
    """
    data = machine.array(values, name="input")
    maximum = machine.array([values[0]], name="maximum")
    machine.parallel_for(data.size, write_to_maximum, data, maximum)
    return int(machine.read(maximum)[0])


# ---- maximum CRCW, mode consistant (section 2.3) : O(1) avec n² PE -----------------


def set_true(i, is_max):
    is_max[i] = 1


def compare_all_pairs(pe, values, is_max):
    i = pe // values.size  # le PE (i, j) porte le numéro i * n + j
    j = pe % values.size
    if values[i] < values[j]:
        is_max[i] = 0  # écritures concurrentes, mais toutes identiques


def write_if_max(i, values, is_max, maximum):
    if is_max[i] == 1:
        # écrit par toutes les occurrences du maximum
        maximum[0] = values[i]


def maximum_crcw_consistent(machine: PRAM, values: Sequence[int]) -> int:
    """Trois pas, ``n²`` PE : travail ``n²``, efficacité ``1/n``.

    >>> from unipram import ConsistentWrite, Model, SimulatedPRAM
    >>> machine = SimulatedPRAM(Model.CRCW, ConsistentWrite())
    >>> maximum_crcw_consistent(machine, [3, 9, 4, 9])
    9
    >>> machine.costs()
    '3 pas, travail 24, 16 PE au plus'
    """
    n = len(values)
    data = machine.array(values, name="input")
    is_max = machine.zeros(n, name="isMax")
    maximum = machine.array([values[0]], name="maximum")
    machine.parallel_for(n, set_true, is_max)
    machine.parallel_for(n * n, compare_all_pairs, data, is_max)
    machine.parallel_for(n, write_if_max, data, is_max, maximum)
    return int(machine.read(maximum)[0])


# ---- maximum CREW (section 2.4) : O(log n) -----------------------------------------


def max_with_neighbour(i, jump, maximum):
    if i + jump < maximum.size:
        maximum[i] = max(maximum[i], maximum[i + jump])


def maximum_crew(
    machine: PRAM, values: Sequence[int], trace: list | None = None
) -> int:
    """Sauts doublants : au pas ``j``,
    ``max[i] = MAX(max[i], max[i+j])``.

    :param trace: si une liste est donnée, on y ajoute le tableau ``max``
        après chaque pas (pour suivre l'exemple du cours).

    >>> from unipram import Model, SimulatedPRAM
    >>> steps = []
    >>> machine = SimulatedPRAM(Model.CREW)
    >>> maximum_crew(machine, [1, 2, 3, 4, 5, 6, 7, 8], steps)
    8
    >>> for row in steps:
    ...     print(row)
    [2, 3, 4, 5, 6, 7, 8, 8]
    [4, 5, 6, 7, 8, 8, 8, 8]
    [8, 8, 8, 8, 8, 8, 8, 8]
    """
    maximum = machine.array(values, name="max")
    jump = 1
    while jump < maximum.size:  # boucle séquentielle : log n tours
        machine.parallel_for(
            maximum.size, max_with_neighbour, jump, maximum
        )
        if trace is not None:
            trace.append(machine.read(maximum).tolist())
        jump *= 2
    return int(machine.read(maximum)[0])


# ---- maximum EREW (section 2.4) : O(log n), deux pas par saut ----------------------


def copy_neighbour(i, jump, maximum, temp):
    if i + jump < maximum.size:
        # seul le PE i lit max[i+j] pendant ce pas
        temp[i] = maximum[i + jump]


def max_with_copy(i, jump, maximum, temp):
    if i + jump < maximum.size:
        # chaque PE ne lit que ses cases
        maximum[i] = max(maximum[i], temp[i])


def maximum_erew(machine: PRAM, values: Sequence[int]) -> int:
    """La lecture concurrente du CREW est séparée en deux pas, grâce à
    ``temp``.

    >>> from unipram import Model, SimulatedPRAM
    >>> machine = SimulatedPRAM(Model.EREW)
    >>> maximum_erew(machine, [8, 7, 6, 5, 4, 3, 2, 1])
    8
    >>> machine.steps, machine.statistics.concurrent_reads
    (6, 1)
    """
    maximum = machine.array(values, name="max")
    temp = machine.zeros(maximum.size, maximum.dtype, name="temp")
    jump = 1
    while jump < maximum.size:
        machine.parallel_for(
            maximum.size, copy_neighbour, jump, maximum, temp
        )
        machine.parallel_for(
            maximum.size, max_with_copy, jump, maximum, temp
        )
        jump *= 2
    return int(machine.read(maximum)[0])
