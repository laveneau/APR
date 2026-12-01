"""Exercice 1 : retourner un tableau, en EREW.

    python exo1.py
    python exo1.py --size 8 --trace
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib.resources.abc import Traversable
from random import Random

from opp.exercise import run_as_script
from opp.pram.costs import CostBounds, constant
from opp.pram.exercise import Case, PramExercise
from opp.pram.work import PramWork, student_folder


class Reversal(PramExercise):
    """Vérifie que le tableau est retourné, en temps constant."""

    signature = "reverse(X)"

    def cases(self, rng: Random, size: int) -> Sequence[Case]:
        """Des valeurs au hasard."""
        values = [rng.randrange(100) for _ in range(size)]
        return [Case([values], values[::-1])]

    def cost_bounds(self, size: int) -> CostBounds:
        """Au plus 10 pas, quelle que soit la taille."""
        return CostBounds(steps=constant(10))


def exercise(folder: Traversable, output: Callable[[str], None] = print) -> PramExercise:
    """L'exercice, pour les algorithmes de ce dossier."""
    return Reversal("1 (retourner un tableau)", PramWork(folder / "exo1.pram"), output)


if __name__ == "__main__":
    run_as_script(exercise(student_folder()))
