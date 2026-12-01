"""Comparaison des coûts PRAM de plusieurs algorithmes, pour plusieurs tailles.

Sur une machine idéale, on ne mesure pas des secondes : on compte les pas, le
travail et les PE. Les tableaux montrent comment ils augmentent avec la taille.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from opp.pram.exercise import PramExercise
from opp.pram.settings import Settings

__all__ = ["CostBenchmark"]


class CostBenchmark:
    """Affiche les coûts de chaque algorithme pour chaque taille."""

    def __init__(self, sizes: Sequence[int], output: Callable[[str], None] = print) -> None:
        self._sizes = sizes
        self._output = output

    def compare(self, title: str, exercises: Sequence[PramExercise]) -> bool:
        """Compare ces exercices ; retourne ``False`` si l'un d'eux est faux."""
        self._output(f"\n{title}")
        works = True
        for exercise in exercises:
            missing = exercise.student.missing()
            if missing:
                self._output(f"  {exercise.name} : à écrire ({', '.join(missing)})")
                continue
            self._output(f"  {exercise.name}, {exercise.model.name}")
            self._output(f"{'n':>10}{'pas':>10}{'travail':>12}{'PE':>10}")
            works = self._rows(exercise) and works
        return works

    def _rows(self, exercise: PramExercise) -> bool:
        """Affiche une ligne par taille ; retourne faux dès qu'un résultat l'est."""
        for size in self._sizes:
            attempt = exercise.attempt(Settings(size))
            if not attempt.works:
                self._output(f"{exercise.data_size(size):>10}  RATÉ : {attempt.problems[0]}")
                return False
            costs = attempt.costs
            self._output(f"{exercise.data_size(size):>10}{costs.steps:>10}"
                         f"{costs.work:>12}{costs.processors:>10}")
        return True
