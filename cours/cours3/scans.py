"""Le patron SCAN sur PRAM, et ses variantes (cours 3, section 4).

========================  ======  ===========  =============  ==================
variante                  modèle  temps        travail        remarque
========================  ======  ===========  =============  ==================
:class:`HillisSteeleScan` EREW    3 log n      3 n log n      celle du cours
:class:`FusedScan`        CREW    log n        n log n        3 fois moins de pas
:class:`BlellochScan`     EREW    2 log n      2 n            travail optimal
:class:`BlockedScan`      EREW    2n/p + log p 2n + p log p   p processeurs
:class:`ReverseScan`      CREW    log n        n log n        de droite à gauche
========================  ======  ===========  =============  ==================

Un scan **inclusif** calcule ``Y[i] = X[0] ⊕ ... ⊕ X[i]`` ; un scan **exclusif**
calcule ``Y[i] = X[0] ⊕ ... ⊕ X[i-1]``, avec ``Y[0] = nil``. Toutes les
variantes inclusives ont la même interface (:class:`Scan`) : un patron qui
utilise un scan (PARTITION, COMPACT...) reçoit la variante en paramètre.
"""

from __future__ import annotations

import functools
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any

from cours.cours3.monoides import Monoid
from unipram import PRAM, PramArray

__all__ = [
    "BlellochExclusiveScan",
    "BlellochScan",
    "BlockedScan",
    "ExclusiveScan",
    "FusedScan",
    "HillisSteeleScan",
    "ReverseScan",
    "Scan",
    "ShiftedExclusiveScan",
]


@functools.cache
# noqa: C901
def _steps(operation: Callable[[Any, Any], Any]) -> SimpleNamespace:
    """Les instructions PRAM des scans, pour une opération donnée."""

    # -- Hillis et Steele, version EREW du cours : trois pas par saut
    def copy_to_aux(i, jump, y, aux):
        aux[i] = y[i]

    def combine_aux(i, jump, y, aux):
        # attention à l'ordre des opérandes
        aux[i] = operation(aux[i], y[i + jump])

    def write_back(i, jump, y, aux):
        y[i + jump] = aux[i]

    # -- Hillis et Steele en un pas (CREW : y[i+j] est lu par i et par
    # i+j)
    def fused_step(i, jump, y):
        y[i + jump] = operation(y[i], y[i + jump])

    # -- scan inverse : Y[i] = X[i] ⊕ X[i+1] ⊕ ... (CREW)
    def reverse_step(i, jump, y):
        if i + jump < y.size:
            y[i] = operation(y[i], y[i + jump])

    # -- Blelloch : montée (réduction en arbre) puis descente
    def pad(i, nil, x, t):
        if i < x.size:
            t[i] = x[i]
        else:
            t[i] = nil

    def up_sweep(k, stride, t):
        i = (k + 1) * 2 * stride - 1
        t[i] = operation(t[i - stride], t[i])

    def clear_last(i, nil, t):
        t[t.size - 1] = nil

    def down_sweep(k, stride, t):
        i = (k + 1) * 2 * stride - 1
        # ce qui précède le sous-arbre gauche
        t[i - stride] = t[i]
        # ... puis le sous-arbre gauche lui-même
        t[i] = operation(t[i], t[i - stride])

    def combine_exclusive(i, exclusive, x, y):
        y[i] = operation(exclusive[i], x[i])

    def copy_prefix(i, t, y):
        y[i] = t[i]

    # -- décalage d'une case vers la droite (scan exclusif à partir d'un
    # inclusif)
    def shift_right(i, nil, y):
        if i == 0:
            y[i] = nil
        else:
            y[i] = y[i - 1]

    # -- scan par blocs avec p processeurs
    def scan_in_block(q, k, block, y):
        i = q * block + k
        if i < y.size:
            y[i] = operation(y[i - 1], y[i])

    def block_total(q, block, y, totals):
        totals[q] = y[min(y.size, (q + 1) * block) - 1]

    def add_offset(q, k, block, offsets, y):
        # les blocs 1 à p-1 ; le bloc 0 n'a rien à ajouter
        i = (q + 1) * block + k
        if i < y.size:
            y[i] = operation(offsets[q], y[i])

    return SimpleNamespace(
        **{
            name: value
            for name, value in locals().items()
            if callable(value) and name != "operation"
        }
    )


class Scan(ABC):
    """Interface commune des scans inclusifs."""

    def __init__(self, monoid: Monoid) -> None:
        self.monoid = monoid
        self.steps = _steps(monoid.operation)

    @abstractmethod
    def apply(self, machine: PRAM, data: PramArray) -> PramArray:
        """Scan inclusif de ``data`` ; retourne le tableau résultat
        (parfois ``data``)."""

    def __call__(
        self, machine: PRAM, values: Sequence[Any], dtype: Any = None
    ) -> list[Any]:
        if len(values) == 0:
            return []
        return machine.read(
            self.apply(machine, machine.array(values, dtype, name="Y"))
        ).tolist()


class HillisSteeleScan(Scan):
    """Scan par sauts doublants, version EREW du cours (section 4.1.1).

    Les trois lignes ``aux[i] ← Y[i]``, ``aux[i] ← aux[i] ⊕ Y[i+j]`` et
    ``Y[i+j] ← aux[i]`` sont trois pas distincts : ainsi aucune case
    n'est lue par deux PE dans le même pas.
    """

    def apply(self, machine: PRAM, data: PramArray) -> PramArray:
        aux = machine.zeros(data.size, data.dtype, name="aux")
        jump = 1
        while jump < data.size:
            for step in (
                self.steps.copy_to_aux,
                self.steps.combine_aux,
                self.steps.write_back,
            ):
                machine.parallel_for(
                    data.size - jump, step, jump, data, aux
                )
            jump *= 2
        return data


class FusedScan(Scan):
    """Le même scan en un pas par saut : ``Y[i+j] ← Y[i] ⊕ Y[i+j]``.
    CREW."""

    def apply(self, machine: PRAM, data: PramArray) -> PramArray:
        jump = 1
        while jump < data.size:
            machine.parallel_for(
                data.size - jump, self.steps.fused_step, jump, data
            )
            jump *= 2
        return data


class ReverseScan(Scan):
    """Scan inclusif de droite à gauche :
    ``Y[i] = X[i] ⊕ X[i+1] ⊕ ... ⊕ X[n-1]``.

    C'est exactement le maximum CREW du cours 2, avec une opération
    quelconque.
    """

    def apply(self, machine: PRAM, data: PramArray) -> PramArray:
        jump = 1
        while jump < data.size:
            machine.parallel_for(
                data.size, self.steps.reverse_step, jump, data
            )
            jump *= 2
        return data


class ExclusiveScan(ABC):
    """Interface commune des scans exclusifs."""

    def __init__(self, monoid: Monoid) -> None:
        self.monoid = monoid

    @abstractmethod
    def apply(self, machine: PRAM, data: PramArray) -> PramArray:
        """Scan exclusif de ``data`` ; retourne le tableau résultat."""

    def __call__(
        self, machine: PRAM, values: Sequence[Any], dtype: Any = None
    ) -> list[Any]:
        if len(values) == 0:
            return []
        return machine.read(
            self.apply(machine, machine.array(values, dtype, name="Y"))
        ).tolist()


class ShiftedExclusiveScan(ExclusiveScan):
    """Scan exclusif = décalage d'une case vers la droite + scan inclusif
    (section 4.2.1)."""

    def __init__(self, inclusive: Scan) -> None:
        super().__init__(inclusive.monoid)
        self.inclusive = inclusive

    def apply(self, machine: PRAM, data: PramArray) -> PramArray:
        steps = _steps(self.monoid.operation)
        machine.parallel_for(
            data.size, steps.shift_right, self.monoid.nil, data
        )
        return self.inclusive.apply(machine, data)


class BlellochExclusiveScan(ExclusiveScan):
    """Scan de Blelloch (1990) : travail ``O(n)`` au lieu de
    ``O(n log n)``.

    Le tableau est complété jusqu'à une puissance de 2 avec ``nil``,
    puis :

    * **montée** : une réduction en arbre, qui laisse les sommes
      partielles des sous-arbres dans les cases d'indice ``2^k·m - 1`` ;
    * **descente** : la racine reçoit ``nil``, puis chaque nœud donne à
      son fils gauche ce qui précède le sous-arbre, et à son fils droit
      ce qui précède plus le total du fils gauche.

    Chaque pas ne lit et n'écrit que deux cases par PE, toutes
    distinctes : EREW.
    """

    def apply(self, machine: PRAM, data: PramArray) -> PramArray:
        steps = _steps(self.monoid.operation)
        size = 1
        while size < data.size:
            size *= 2
        tree = machine.zeros(size, data.dtype, name="tree")
        machine.parallel_for(
            size, steps.pad, self.monoid.nil, data, tree
        )
        stride = 1
        while stride < size:
            machine.parallel_for(
                size // (2 * stride), steps.up_sweep, stride, tree
            )
            stride *= 2
        machine.parallel_for(1, steps.clear_last, self.monoid.nil, tree)
        stride = size // 2
        while stride >= 1:
            machine.parallel_for(
                size // (2 * stride), steps.down_sweep, stride, tree
            )
            stride //= 2
        result = machine.zeros(data.size, data.dtype, name="Y")
        machine.parallel_for(data.size, steps.copy_prefix, tree, result)
        return result


class BlellochScan(Scan):
    """Scan inclusif de Blelloch : le scan exclusif, plus un MAP
    ``Y[i] = E[i] ⊕ X[i]``."""

    def apply(self, machine: PRAM, data: PramArray) -> PramArray:
        exclusive = BlellochExclusiveScan(self.monoid).apply(
            machine, data
        )
        result = machine.zeros(data.size, data.dtype, name="Y")
        machine.parallel_for(
            data.size,
            self.steps.combine_exclusive,
            exclusive,
            data,
            result,
        )
        return result


class BlockedScan(Scan):
    """Scan avec ``p`` processeurs (section 4.1.2), en trois étapes.

    1. chaque PE fait le scan séquentiel de son bloc (un élément par
       pas) ;
    2. on fait le scan des totaux des blocs, avec le scan
       ``totals_scan`` ;
    3. chaque PE (sauf le premier) ajoute à son bloc le total des blocs
       précédents.
    """

    def __init__(
        self,
        monoid: Monoid,
        processors: int,
        totals_scan: type[Scan] = HillisSteeleScan,
    ) -> None:
        super().__init__(monoid)
        self.processors = processors
        self.totals_scan = totals_scan(monoid)

    def apply(self, machine: PRAM, data: PramArray) -> PramArray:
        p = min(self.processors, data.size)
        block = -(-data.size // p)
        p = -(-data.size // block)  # nombre de blocs non vides
        for k in range(1, block):
            machine.parallel_for(
                p, self.steps.scan_in_block, k, block, data
            )
        totals = machine.zeros(p, data.dtype, name="totals")
        machine.parallel_for(
            p, self.steps.block_total, block, data, totals
        )
        totals = self.totals_scan.apply(machine, totals)
        for k in range(block):
            machine.parallel_for(
                p - 1, self.steps.add_offset, k, block, totals, data
            )
        return data
