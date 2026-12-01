"""Exercice 3 : un scan avec p PE seulement (théorème de Brent).

Il utilise votre scan EREW de l'exercice 1.

    python exo3.py
    python exo3.py --size 16 --processors 4 --trace
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from importlib.resources.abc import Traversable

from opp.exercise import run_as_script
from opp.pram.costs import Bound, CostBounds, log2
from opp.pram.exercise import PramExercise
from opp.pram.work import PramWork, student_folder
from scan_exercise import Monoid, ScanExercise


class Blocked(ScanExercise):
    """Le scan par blocs, avec un nombre fixe de PE."""

    signature = "block_scan(Y, p, op, scan)"
    default_size = 256

    def __init__(self, name: str, student: PramWork,
                 output: Callable[[str], None] = print, processors: int = 8) -> None:
        super().__init__(name, student, output)
        self.processors = processors

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Ajoute le nombre de PE."""
        super().add_arguments(parser)
        parser.add_argument("--processors", type=int, default=self.processors,
                            help="nombre de PE (défaut : %(default)s)")

    def read_arguments(self, arguments: argparse.Namespace) -> None:
        """Retient aussi le nombre de PE."""
        super().read_arguments(arguments)
        self.processors = arguments.processors

    def parameters(self, monoid: Monoid) -> Sequence[object]:
        """Le nombre de PE, puis l'opération ; ``scan`` est ajouté ensuite."""
        return [self.processors, *super().parameters(monoid)]

    def cost_bounds(self, size: int) -> CostBounds:
        """Un nombre de pas en O(n/p + log p), et au plus p PE."""
        p = self.processors
        block = -(-size // p)
        return CostBounds(steps=Bound(6 * block + 8 * (log2(p) + 2), "O(n/p + log p)"),
                          processors=Bound(p, "p PE"))


def exercise(folder: Traversable, processors: int = 8,
             output: Callable[[str], None] = print) -> PramExercise:
    """L'exercice, pour les algorithmes de ce dossier."""
    scan = PramWork(folder / "exo1_erew.pram")
    return Blocked("3 (scan par blocs)", PramWork(folder / "exo3.pram", [scan]), output,
                   processors)


if __name__ == "__main__":
    run_as_script(exercise(student_folder()))
