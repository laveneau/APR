"""Opérations associatives avec leur élément neutre (« monoïdes »), pour REDUCE et SCAN.

Un patron REDUCE ou SCAN est paramétré par une opération associative ``⊕`` et
son élément neutre (le *nil* du cours) : ensemble, ils forment un monoïde. Les
opérations sont des fonctions Python simples, compilables pour un GPU (pas de
lambda ; évitez les noms ``plus``, ``min``, ``max``, réservés en Metal).

Associative ne veut pas dire commutative : :data:`CARRY` (propagation de
retenue) et :data:`FIRST` ne le sont pas, et les patrons respectent l'ordre
des opérandes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "ADDITION",
    "CARRY",
    "MAXIMUM",
    "MINIMUM",
    "MULTIPLICATION",
    "Monoid",
    "addition",
    "carry",
    "maximum",
    "minimum",
    "multiplication",
]


@dataclass(frozen=True)
class Monoid:
    """Une opération associative et son élément neutre."""

    operation: Callable[[Any, Any], Any]
    nil: Any
    name: str = ""

    def fold(self, values: Any) -> Any:
        """Réduction séquentielle, de gauche à droite (pour vérifier les
        patrons)."""
        result = self.nil
        for value in values:
            result = self.operation(result, value)
        return result

    def sequential_scan(self, values: Any) -> list[Any]:
        """Scan inclusif séquentiel (pour vérifier les patrons)."""
        result, accumulator = [], self.nil
        for value in values:
            accumulator = self.operation(accumulator, value)
            result.append(accumulator)
        return result


def addition(a, b):
    return a + b


def multiplication(a, b):
    return a * b


def maximum(a, b):
    return max(a, b)


def minimum(a, b):
    return min(a, b)


#: états d'une position dans une addition binaire (voir
# ``applications.py``)
KILL, PROPAGATE, GENERATE = 0, 1, 2


def carry(low, high):
    """Retenue sortant de deux tranches de bits consécutives (``low`` est
    la moins forte).

    La tranche forte décide, sauf si elle se contente de propager la
    retenue reçue : alors c'est la tranche faible qui décide.
    Associative, pas commutative.
    """
    return low if high == 1 else high


ADDITION = Monoid(addition, 0, "addition")
MULTIPLICATION = Monoid(multiplication, 1, "multiplication")
MAXIMUM = Monoid(maximum, int(np.iinfo(np.int32).min), "maximum")
MINIMUM = Monoid(minimum, int(np.iinfo(np.int32).max), "minimum")
CARRY = Monoid(carry, PROPAGATE, "retenue")
