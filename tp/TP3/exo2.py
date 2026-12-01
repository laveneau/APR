"""Exercice 2 : le scan de Blelloch, au travail en O(n) (EREW, n puissance de 2).

    python exo2.py
    python exo2.py --size 8 --trace
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib.resources.abc import Traversable

from opp.exercise import run_as_script
from opp.pram.costs import CostBounds, linear, log2, logarithmic
from opp.pram.exercise import PramExercise
from opp.pram.work import PramWork, student_folder
from scan_exercise import Monoid, ScanExercise


class Blelloch(ScanExercise):
    """Le scan de Blelloch, qui a aussi besoin de l'élément neutre."""

    signature = "scan(Y, op, neutral)"

    def parameters(self, monoid: Monoid) -> Sequence[object]:
        """L'opération, puis son élément neutre."""
        return [*super().parameters(monoid), monoid.neutral]

    def data_size(self, size: int) -> int:
        """La puissance de 2 suivante : l'arbre doit être complet."""
        return 1 << log2(size)  # la puissance de 2 suivante

    def cost_bounds(self, size: int) -> CostBounds:
        """Un nombre de pas en O(log n), et un travail en O(n)."""
        # deux parcours de l'arbre, au lieu d'un : le double de pas par niveau
        return CostBounds(steps=logarithmic(size, 16), work=linear(size, 10))


def exercise(folder: Traversable, output: Callable[[str], None] = print) -> PramExercise:
    """L'exercice, pour les algorithmes de ce dossier."""
    return Blelloch("2 (scan de Blelloch)", PramWork(folder / "exo2.pram"), output)


if __name__ == "__main__":
    run_as_script(exercise(student_folder()))
