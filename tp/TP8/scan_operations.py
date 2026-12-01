"""Les opérations utilisées pour vérifier les SCAN."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import accumulate
from typing import Any

import numpy as np


def addition(a, b):
    """Une opération associative et commutative."""
    return a + b


def largest(a, b):
    """Le plus grand des deux nombres."""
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
class ScanOperation:
    """Un foncteur, le même SCAN avec NumPy, et un générateur de données."""

    name: str
    functor: Callable[[Any, Any], Any]
    expected: Callable[[np.ndarray], np.ndarray]
    sample: Callable[[np.random.Generator, int], np.ndarray]


SUM = ScanOperation(
    "somme", addition, lambda values: np.cumsum(values, dtype=values.dtype),
    lambda rng, size: rng.integers(-99, 100, size).astype(np.int32))

#: des réels tous négatifs : 0 n'est pas l'élément neutre du maximum
MAXIMUM = ScanOperation(
    "maximum de réels négatifs", largest, np.maximum.accumulate,
    lambda rng, size: -1 - rng.random(size, np.float32))

#: les coefficients a sont impairs : leur produit n'est jamais nul modulo 256
COMPOSITION = ScanOperation(
    "composition (non commutative)", compose,
    lambda values: np.array(list(accumulate(values.tolist(), compose)), values.dtype),
    lambda rng, size: rng.integers(0, 1 << 16, size).astype(np.int32) | 1)

#: toutes sont associatives ; la dernière n'est pas commutative
OPERATIONS = (SUM, MAXIMUM, COMPOSITION)
