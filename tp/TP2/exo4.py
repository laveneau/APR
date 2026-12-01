"""Exercice 4 : quatre façons de calculer un maximum. Temps ou travail, il faut choisir !

    python exo4.py
    python exo4.py --variant 3 --size 8 --trace
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib.resources.abc import Traversable
from random import Random

from opp.exercise import run_as_script
from opp.pram.costs import Bound, CostBounds, constant, linear, logarithmic
from opp.pram.exercise import Case, PramExercise
from opp.pram.series import PramSeries
from opp.pram.work import PramWork, student_folder
from unipram import ConsistentWrite, Model


class MaximumExercise(PramExercise):
    """Vérifie un maximum ; chaque variante donne son modèle et ses coûts."""

    signature = "maximum(M)"
    default_size = 128

    def cases(self, rng: Random, size: int) -> Sequence[Case]:
        """Des valeurs au hasard, puis des valeurs toutes égales."""
        values = [rng.randrange(-100, 100) for _ in range(size)]
        same = [-5] * size
        return [Case([values], max(values), "des valeurs au hasard"),
                Case([same], -5, "des valeurs toutes égales")]

    def cost_bounds(self, size: int) -> CostBounds:
        """Un nombre de pas en O(log n)."""
        return CostBounds(steps=logarithmic(size))


class ConcurrentDoubling(MaximumExercise):
    """Les sauts doublants, avec des lectures simultanées."""

    model = Model.CREW


class ExclusiveDoubling(MaximumExercise):
    """Les sauts doublants, sans lecture simultanée."""

    model = Model.EREW


class Tree(MaximumExercise):
    """La réduction en arbre, qui fait le moins de travail."""

    model = Model.EREW

    def cost_bounds(self, size: int) -> CostBounds:
        """Un nombre de pas en O(log n), et un travail en O(n)."""
        return CostBounds(steps=logarithmic(size), work=linear(size))


class Constant(MaximumExercise):
    """Le maximum en temps constant, avec des écritures simultanées."""

    model = Model.CRCW
    writes = ConsistentWrite()

    def cost_bounds(self, size: int) -> CostBounds:
        """Au plus 15 pas, mais avec n² PE."""
        return CostBounds(steps=constant(15), processors=Bound(size * size, "O(n²)"))


def exercise(folder: Traversable, output: Callable[[str], None] = print) -> PramSeries:
    """L'exercice, pour les algorithmes de ce dossier."""
    return PramSeries("4 (maximum)", [
        ConcurrentDoubling("sauts doublants, fourni", PramWork(folder / "exo4_crew.pram")),
        ExclusiveDoubling("variable temporaire", PramWork(folder / "exo4_erew.pram")),
        Tree("en arbre", PramWork(folder / "exo4_tree.pram")),
        Constant("en temps constant", PramWork(folder / "exo4_constant.pram")),
    ], output)


if __name__ == "__main__":
    run_as_script(exercise(student_folder()))
