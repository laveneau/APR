"""Exercice 4 : le tri par base, avec PARTITION.

    python exo4.py --device sim
    python exo4.py --size 16777216 --threads 1024 256 64
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import unigpu as gpu

from array_exercise import ArrayExercise
from opp.cases import Case
from opp.exercise import run_as_script


class Exercise4(ArrayExercise):
    """Trie des entiers non signés de 32 bits."""

    size = 500  # 32 passes : c'est long sur le simulateur

    def main_case(self) -> Case:
        """Des clés au hasard, en nombre choisi."""
        keys = self.keys(np.random.default_rng(1), self.size)
        return self.case_of("clés au hasard", keys)

    def other_cases(self) -> Iterable[Case]:
        """Des clés égales, extrêmes ou peu nombreuses."""
        rng = np.random.default_rng(0)
        yield self.case_of("une seule clé", self.keys(rng, 1))
        yield self.case_of("clés égales", np.full(70, 5, np.uint32))
        yield self.case_of("plus petites et plus grandes clés",
                           np.array([0xFFFFFFFF, 0, 1 << 31, (1 << 31) - 1, 1], np.uint32))
        yield self.case_of("clés au hasard", self.keys(rng, 1100))

    @staticmethod
    def keys(rng: np.random.Generator, size: int) -> np.ndarray:
        """Des clés au hasard, parmi tous les entiers de 32 bits."""
        return rng.integers(0, 1 << 32, size, dtype=np.uint32)

    def case_of(self, name: str, keys: np.ndarray) -> Case:
        """Compare votre résultat au tri de NumPy."""

        def launch(inputs: Sequence[gpu.DeviceArray], results: Sequence[gpu.DeviceArray],
                   threads: int) -> None:
            self.student(*inputs, *results, threads)

        return self.array_case(name, [keys], lambda: np.sort(keys), launch)


if __name__ == "__main__":
    from student.exo4 import RadixSortWork

    run_as_script(Exercise4("4 (tri par base)", RadixSortWork()))
