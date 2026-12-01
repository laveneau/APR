"""Les opérations utilisées pour vérifier les réductions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import reduce
from typing import Any

import numpy as np

from segments import SEGMENT


def addition(a, b):
    """L'opération de la somme."""
    return a + b


def largest(a, b):
    """L'opération du maximum."""
    return a if a > b else b


def compose(f, g):
    """La composée de deux fonctions affines : associative, mais PAS commutative.

    L'entier ``a + 256 * b`` représente la fonction qui à x associe a * x + b,
    modulo 256. Le résultat est la fonction qui à x associe f(g(x)).
    """
    a = ((f & 255) * (g & 255)) & 255
    b = ((f & 255) * (g >> 8) + (f >> 8)) & 255
    return a + (b << 8)


@dataclass(frozen=True)
class Operation:
    """Un foncteur, la même réduction avec NumPy (une ligne par segment), et un
    générateur de données."""

    name: str
    functor: Callable[[Any, Any], Any]
    reduce_rows: Callable[[np.ndarray], np.ndarray]
    sample: Callable[[np.random.Generator, int], np.ndarray]

    def expected(self, values: np.ndarray) -> np.ndarray:
        """Chaque case reçoit la réduction de son segment."""
        totals = self.reduce_rows(values.reshape(-1, SEGMENT))
        return np.repeat(totals, SEGMENT).astype(values.dtype)


SUM = Operation(
    "somme", addition, lambda rows: rows.sum(axis=1),
    lambda rng, size: rng.integers(-99, 100, size).astype(np.int32))

#: des réels tous négatifs : 0 n'est pas l'élément neutre du maximum
MAXIMUM = Operation(
    "maximum de réels négatifs", largest, lambda rows: rows.max(axis=1),
    lambda rng, size: -1 - rng.random(size, np.float32))

#: les coefficients a sont impairs : leur produit n'est jamais nul modulo 256
COMPOSITION = Operation(
    "composition (non commutative)", compose, lambda rows: reduce(compose, rows.T),
    lambda rng, size: rng.integers(0, 1 << 16, size).astype(np.int32) | 1)

COMMUTATIVE = (SUM, MAXIMUM)
ASSOCIATIVE = (*COMMUTATIVE, COMPOSITION)
