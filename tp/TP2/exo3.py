"""Exercice 3 : deux tableaux sont-ils égaux ? En temps constant, en CRCW consistant.

    python exo3.py
    python exo3.py --size 8 --trace
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib.resources.abc import Traversable
from random import Random

from opp.exercise import run_as_script
from opp.pram.costs import CostBounds, constant
from opp.pram.exercise import Case, PramExercise
from opp.pram.work import PramWork, student_folder
from unipram import ConsistentWrite, Model


class Comparison(PramExercise):
    """Vérifie la comparaison de deux tableaux, en temps constant."""

    signature = "equal(A, B)"
    model = Model.CRCW
    writes = ConsistentWrite()

    def cases(self, rng: Random, size: int) -> Sequence[Case]:
        """Deux tableaux égaux, presque égaux, ou tout différents."""
        values = [rng.randrange(10) for _ in range(size)]
        one, other = values.copy(), [value + 1 for value in values]
        one[rng.randrange(size)] += 1
        return [Case([values, values.copy()], True, "deux tableaux égaux"),
                Case([values, one], False, "une seule case est différente"),
                Case([values, other], False, "toutes les cases sont différentes")]

    def cost_bounds(self, size: int) -> CostBounds:
        """Au plus 10 pas, quelle que soit la taille."""
        return CostBounds(steps=constant(10))


def exercise(folder: Traversable, output: Callable[[str], None] = print) -> PramExercise:
    """L'exercice, pour les algorithmes de ce dossier."""
    return Comparison("3 (égalité)", PramWork(folder / "exo3.pram"), output)


if __name__ == "__main__":
    run_as_script(exercise(student_folder()))
