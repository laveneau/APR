"""Exercice 1 : trois scans, d'abord un lent, puis deux rapides.

    python exo1.py
    python exo1.py --variant 1 --size 8 --trace
"""

from __future__ import annotations

from collections.abc import Callable
from importlib.resources.abc import Traversable

from opp.exercise import run_as_script
from opp.pram.costs import CostBounds, logarithmic
from opp.pram.series import PramSeries
from opp.pram.work import PramWork, student_folder
from scan_exercise import ScanExercise
from unipram import Model


class Naive(ScanExercise):
    """Le scan naïf ; ses coûts ne sont pas limités."""

    model = Model.EREW


class ConcurrentDoubling(ScanExercise):
    """Les sauts doublants, avec des lectures simultanées."""

    model = Model.CREW

    def cost_bounds(self, size: int) -> CostBounds:
        """Un nombre de pas en O(log n)."""
        return CostBounds(steps=logarithmic(size))


class ExclusiveDoubling(ConcurrentDoubling):
    """Les sauts doublants, sans lecture simultanée."""

    model = Model.EREW


def exercise(folder: Traversable, output: Callable[[str], None] = print) -> PramSeries:
    """L'exercice, pour les algorithmes de ce dossier."""
    return PramSeries("1 (scan)", [
        Naive("naïf", PramWork(folder / "exo1_naive.pram")),
        ConcurrentDoubling("sauts doublants", PramWork(folder / "exo1_crew.pram")),
        ExclusiveDoubling("variable temporaire", PramWork(folder / "exo1_erew.pram")),
    ], output)


if __name__ == "__main__":
    run_as_script(exercise(student_folder()))
