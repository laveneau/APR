"""Exercice 2 : la somme de chaque case et de ses deux voisines, sur un anneau.

    python exo2.py
    python exo2.py --variant 2 --size 8 --trace
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib.resources.abc import Traversable
from random import Random

from opp.exercise import run_as_script
from opp.pram.costs import CostBounds, constant
from opp.pram.exercise import Case, PramExercise
from opp.pram.series import PramSeries
from opp.pram.work import PramWork, student_folder
from unipram import Model


class NeighbourSum(PramExercise):
    """Vérifie la somme des voisines ; chaque variante donne son modèle."""

    signature = "neighbours(X)"

    def cases(self, rng: Random, size: int) -> Sequence[Case]:
        """Des valeurs au hasard ; le tableau est circulaire."""
        values = [rng.randrange(100) for _ in range(size)]
        return [Case([values], [values[i - 1] + values[i] + values[(i + 1) % size]
                                for i in range(size)])]

    def cost_bounds(self, size: int) -> CostBounds:
        """Au plus 15 pas, quelle que soit la taille."""
        return CostBounds(steps=constant(15))


class ConcurrentNeighbourSum(NeighbourSum):
    """La première variante : les lectures simultanées sont permises."""

    model = Model.CREW


class ExclusiveNeighbourSum(NeighbourSum):
    """La seconde variante : elles sont interdites."""

    model = Model.EREW


def exercise(folder: Traversable, output: Callable[[str], None] = print) -> PramSeries:
    """L'exercice, pour les algorithmes de ce dossier."""
    return PramSeries("2 (somme des voisines)", [
        ConcurrentNeighbourSum("en un pas parallèle", PramWork(folder / "exo2_crew.pram")),
        ExclusiveNeighbourSum("avec une variable privée",
                              PramWork(folder / "exo2_erew.pram")),
    ], output)


if __name__ == "__main__":
    run_as_script(exercise(student_folder()))
