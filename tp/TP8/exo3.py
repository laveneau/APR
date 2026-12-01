"""Exercice 3 : PARTITION, avec un seul SCAN.

    python exo3.py --device sim
    python exo3.py --size 16777216 --threads 1024 256 64
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import unigpu as gpu

from array_exercise import ArrayExercise
from opp.cases import Case
from opp.exercise import run_as_script


class Exercise3(ArrayExercise):
    """Les valeurs marquées 1 d'abord, sans changer l'ordre de chaque groupe."""

    def main_case(self) -> Case:
        """Des valeurs et des marques au hasard, de la taille choisie."""
        return self.random_case(np.random.default_rng(1), self.size)

    def other_cases(self) -> Iterable[Case]:
        """L'exemple du sujet, des marques toutes égales, puis d'autres tailles."""
        rng = np.random.default_rng(0)
        values = np.arange(1, 9, dtype=np.uint32)
        yield self.case_of("exemple du sujet", values, values > 4)
        values = rng.integers(0, 1 << 32, 1500, dtype=np.uint32)
        yield self.case_of("aucun 1", values, np.zeros(values.size))
        yield self.case_of("que des 1", values, np.ones(values.size))
        for size in (1, 33, 4097):
            yield self.random_case(rng, size)

    def random_case(self, rng: np.random.Generator, size: int) -> Case:
        """Un cas de cette taille, avec des marques au hasard."""
        values = rng.integers(0, 1 << 32, size, dtype=np.uint32)
        return self.case_of("marques au hasard", values, rng.integers(0, 2, size))

    def case_of(self, name: str, values: np.ndarray, marks: np.ndarray) -> Case:
        """Compare votre résultat à celui du calcul avec NumPy."""
        flags = marks.astype(np.int32)

        def launch(inputs: Sequence[gpu.DeviceArray], results: Sequence[gpu.DeviceArray],
                   threads: int) -> None:
            self.student(*inputs, *results, threads)

        def expected() -> np.ndarray:
            return np.concatenate([values[flags == 1], values[flags == 0]])

        return self.array_case(name, [values, flags], expected, launch)


if __name__ == "__main__":
    from student.exo3 import PartitionWork

    run_as_script(Exercise3("3 (PARTITION)", PartitionWork()))
