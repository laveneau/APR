"""Partie commune des exercices sur le SCAN (exercices 1, 2 et 5)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import unigpu as gpu

from array_exercise import ArrayExercise
from opp.cases import Case
from scan_operations import OPERATIONS, SUM, ScanOperation


class ScanExercise(ArrayExercise):
    """Un SCAN inclusif ; l'ordre des opérandes doit être respecté."""

    #: un bloc incomplet, un bloc plein, puis plusieurs niveaux de récursion
    other_sizes = (1, 2, 33, 1024, 4097)

    def main_case(self) -> Case:
        """Une somme, sur un tableau de la taille choisie."""
        return self.case_of(SUM, SUM.sample(np.random.default_rng(1), self.size))

    def other_cases(self) -> Iterable[Case]:
        """Chaque opération, sur des tableaux de plusieurs tailles."""
        rng = np.random.default_rng(0)
        return (self.case_of(operation, operation.sample(rng, size))
                for operation in OPERATIONS for size in self.other_sizes)

    def case_of(self, operation: ScanOperation, values: np.ndarray) -> Case:
        """Compare votre SCAN de ces valeurs au calcul avec NumPy."""

        def launch(inputs: Sequence[gpu.DeviceArray], results: Sequence[gpu.DeviceArray],
                   threads: int) -> None:
            self.student(operation.functor, *inputs, *results, threads)

        return self.array_case(operation.name, [values],
                               lambda: operation.expected(values), launch)
