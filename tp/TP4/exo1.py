"""Exercice 1 : la racine de chaque nœud d'une forêt, en montant puis en sautant (CREW).

Un nœud ``i`` a pour père ``parent[i]`` ; une racine est son propre père.

    python exo1.py
    python exo1.py --variant 2 --size 8 --trace
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib.resources.abc import Traversable
from random import Random

from forests import random_chain, random_forest, roots_of
from opp.exercise import run_as_script
from opp.pram.costs import CostBounds, logarithmic
from opp.pram.exercise import Case, PramExercise
from opp.pram.series import PramSeries
from opp.pram.work import PramWork, student_folder
from unipram import Model


class RootsExercise(PramExercise):
    """Vérifie les racines d'une forêt ; chaque variante a ses coûts."""

    signature = "roots(parent)"
    model = Model.CREW
    default_size = 128

    def cases(self, rng: Random, size: int) -> Sequence[Case]:
        """Une chaîne, le cas le plus long, puis une forêt au hasard."""
        chain, forest = random_chain(rng, size), random_forest(rng, size)
        return [Case([chain], roots_of(chain), "une chaîne"),
                Case([forest], roots_of(forest), "une forêt")]


class Climbing(RootsExercise):
    """Chaque nœud monte d'un père à la fois : aucune limite de coût."""


class Jumping(RootsExercise):
    """Chaque nœud saute de plus en plus loin."""

    def cost_bounds(self, size: int) -> CostBounds:
        """Un nombre de pas en O(log n)."""
        return CostBounds(steps=logarithmic(size))


def exercise(folder: Traversable, output: Callable[[str], None] = print) -> PramSeries:
    """L'exercice, pour les algorithmes de ce dossier."""
    return PramSeries("1 (racines d'une forêt)", [
        Climbing("un père à la fois", PramWork(folder / "exo1_climb.pram")),
        Jumping("saut de pointeurs", PramWork(folder / "exo1_jump.pram")),
    ], output)


if __name__ == "__main__":
    run_as_script(exercise(student_folder()))
