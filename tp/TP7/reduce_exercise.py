"""Partie commune des quatre exercices : image, nombres de threads et vérifications."""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from functools import partial

import numpy as np
import unigpu as gpu

from operations import ASSOCIATIVE, SUM, Operation
from opp.cases import Case, Output
from opp.comparison import Comparison
from opp.image_exercise import ImageExercise
from segments import SEGMENT, from_segments, to_segments


class SegmentComparison(Comparison):
    """Compare des segments, et donne la position de la première erreur."""

    def place(self, index: int) -> str:
        """Le numéro du segment, et la position dans ce segment."""
        segment, position = divmod(index, SEGMENT)
        return f"Segment {segment}, case {position}"


class ReduceExercise(ImageExercise):
    """Chaque carré de 32 x 32 pixels prend sa couleur moyenne.

    Le travail de l'étudiant calcule la réduction de chaque segment. Une
    sous-classe choisit les opérations qu'il doit accepter.
    """

    operations: Sequence[Operation] = ASSOCIATIVE
    thread_counts: Sequence[int] = (SEGMENT,)
    default_shape = (50, 80)  # petite : le simulateur est lent

    def describe(self) -> str:
        """La taille de l'image, et le nombre de segments."""
        return f"{super().describe()}, {self.case.inputs[0].size // SEGMENT} segments"

    def image_case(self, image: np.ndarray) -> Case:
        """La somme des couleurs de chaque carré."""
        return self.case_of("image", SUM, to_segments(image))

    def to_image(self, results: Sequence[np.ndarray]) -> np.ndarray:
        """Divise les sommes pour obtenir l'image des couleurs moyennes."""
        height, width, _ = self.image.shape
        return from_segments(results[0] // SEGMENT, height, width)

    def other_cases(self) -> Iterator[Case]:
        """D'autres opérations et d'autres données, dont un seul segment."""
        rng = np.random.default_rng(0)
        for operation in self.operations:
            for nb_segments in (1, 3):
                yield self.case_of(f"{operation.name}, {nb_segments} segment(s)", operation,
                                   operation.sample(rng, nb_segments * SEGMENT))

    def case_of(self, name: str, operation: Operation, values: np.ndarray) -> Case:
        """Un calcul par nombre de threads, avec le même résultat attendu."""

        def launch(inputs: Sequence[gpu.DeviceArray], results: Sequence[gpu.DeviceArray],
                   threads: int) -> None:
            self.student(operation.functor, *inputs, *results, threads)

        return Case(name, [values], [Output(np.full_like(values, -1), SegmentComparison())],
                    lambda: [operation.expected(values)],
                    {f"{threads} threads par bloc": partial(launch, threads=threads)
                     for threads in self.thread_counts})


class ThreadsExercise(ReduceExercise):
    """Un exercice qui accepte plusieurs nombres de threads par bloc."""

    thread_counts = (1024, 512, 256, 128, 64, 32)

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Ajoute les nombres de threads par bloc."""
        super().add_arguments(parser)
        parser.add_argument("--threads", type=int, nargs="+", choices=self.thread_counts,
                            default=self.thread_counts,
                            help="les nombres de threads par bloc à essayer")

    def read_arguments(self, arguments: argparse.Namespace) -> None:
        """Retient aussi les nombres de threads choisis."""
        super().read_arguments(arguments)
        self.thread_counts = tuple(arguments.threads)
