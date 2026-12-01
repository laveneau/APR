"""Exercice 3 (bonus) : évaluer ``A[0] + A[1] x + ... + A[n-1] x^(n-1)``, en EREW.

    python exo3.py
    python exo3.py --variant 2 --size 8 --trace
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from importlib.resources.abc import Traversable
from random import Random

import patterns
from opp.exercise import run_as_script
from opp.pram.costs import Bound, CostBounds, logarithmic
from opp.pram.exercise import Case, PramExercise
from opp.pram.series import PramSeries
from opp.pram.work import PramWork, student_folder


class PolynomialExercise(PramExercise):
    """Vérifie la valeur d'un polynôme ; chaque variante a ses coûts."""

    default_size = 128

    def cases(self, rng: Random, size: int) -> Sequence[Case]:
        """Le même polynôme, avec un x positif puis un x négatif."""
        coefficients = [rng.randrange(-9, 10) for _ in range(size)]
        return [Case([coefficients, x, *self.operations()],
                     sum(a * x**k for k, a in enumerate(coefficients)), f"x = {x}")
                for x in (2, -3)]

    def operations(self) -> Sequence[object]:
        """Les opérations que reçoit l'algorithme."""
        return []


class Horner(PolynomialExercise):
    """La méthode de Horner, en séquentiel."""

    signature = "polynomial(A, x)"

    def cost_bounds(self, size: int) -> CostBounds:
        """Un seul PE."""
        return CostBounds(processors=Bound(1, "un seul PE"))


class Parallel(PolynomialExercise):
    """Les puissances de x, puis la somme, avec des patrons."""

    signature = "polynomial(A, x, add, multiply, scan, reduce)"

    def operations(self) -> Sequence[object]:
        """L'addition et la multiplication."""
        return [operator.add, operator.mul]

    def cost_bounds(self, size: int) -> CostBounds:
        """Un nombre de pas en O(log n)."""
        return CostBounds(steps=logarithmic(size, 12))


def exercise(folder: Traversable, output: Callable[[str], None] = print) -> PramSeries:
    """L'exercice, pour les algorithmes de ce dossier."""
    calls = [patterns.scan(), patterns.reduce()]
    return PramSeries("3 (polynôme)", [
        Horner("Horner, un seul PE", PramWork(folder / "exo3_horner.pram")),
        Parallel("SCAN, MAP et REDUCE", PramWork(folder / "exo3_parallel.pram", calls)),
    ], output)


if __name__ == "__main__":
    run_as_script(exercise(student_folder()))
