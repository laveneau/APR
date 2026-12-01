"""Exercice 2 : supprimer les doublons d'un tableau trié (MAP, SCAN, SCATTER).

    python exo2.py
    python exo2.py --variant 1 --size 8 --trace
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from importlib.resources.abc import Traversable
from random import Random

import patterns
from opp.exercise import run_as_script
from opp.pram.costs import CostBounds, logarithmic
from opp.pram.exercise import Case, PramExercise
from opp.pram.series import PramSeries
from opp.pram.work import PramWork, student_folder
from unipram import Model


class Duplicates(PramExercise):
    """Vérifie la suppression des doublons d'un tableau trié."""

    signature = "unique(X, add, scan)"
    default_size = 128

    def cases(self, rng: Random, size: int) -> Sequence[Case]:
        """Des valeurs au hasard, toutes égales, puis toutes différentes."""
        values = sorted(rng.randrange(max(2, size // 2)) for _ in range(size))
        same, different = [7] * size, list(range(size))
        return [Case([data, operator.add], sorted(set(data)), title)
                for title, data in (("des valeurs au hasard", values),
                                    ("des valeurs toutes égales", same),
                                    ("des valeurs toutes différentes", different))]

    def cost_bounds(self, size: int) -> CostBounds:
        """Un nombre de pas en O(log n)."""
        return CostBounds(steps=logarithmic(size, 10))


class ConcurrentDuplicates(Duplicates):
    """La première variante : les lectures simultanées sont permises."""

    model = Model.CREW


class ExclusiveDuplicates(Duplicates):
    """La seconde variante : elles sont interdites."""

    model = Model.EREW


def exercise(folder: Traversable, output: Callable[[str], None] = print) -> PramSeries:
    """L'exercice, pour les algorithmes de ce dossier."""
    calls = [patterns.scan()]
    return PramSeries("2 (supprimer les doublons)", [
        ConcurrentDuplicates("MAP, SCAN, SCATTER",
                             PramWork(folder / "exo2_crew.pram", calls)),
        ExclusiveDuplicates("avec une variable privée",
                            PramWork(folder / "exo2_erew.pram", calls)),
    ], output)


if __name__ == "__main__":
    run_as_script(exercise(student_folder()))
