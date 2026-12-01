"""Partie commune des cinq exercices : tableaux et nombres de threads."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from functools import partial

import numpy as np

from opp.cases import Case, CaseExercise, Output

#: lance le travail de l'étudiant : données, tableaux résultats, et ``threads``, le
#: nombre de threads par bloc
ThreadLaunch = Callable[..., None]


class ArrayExercise(CaseExercise):
    """Un exercice sur des tableaux, lancé avec plusieurs nombres de threads par bloc."""

    size = 3000  # petite : le simulateur est lent
    thread_counts: Sequence[int] = (256, 64)

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Ajoute la taille du tableau et les nombres de threads."""
        parser.add_argument("-s", "--size", type=int, default=self.size,
                            help="nombre de valeurs du tableau")
        parser.add_argument("--threads", type=int, nargs="+", default=self.thread_counts,
                            choices=(32, 64, 128, 256, 512, 1024),
                            help="les nombres de threads par bloc à essayer")
        super().add_arguments(parser)

    def read_arguments(self, arguments: argparse.Namespace) -> None:
        """Retient aussi cette taille et ces nombres."""
        super().read_arguments(arguments)
        self.size, self.thread_counts = arguments.size, tuple(arguments.threads)

    def describe(self) -> str:
        """La taille du tableau."""
        return f"{self.size} valeurs"

    def array_case(self, name: str, inputs: Sequence[np.ndarray],
                   expected: Callable[[], np.ndarray], launch: ThreadLaunch) -> Case:
        """Un cas lancé avec chaque nombre de threads ; son résultat est rempli de 99."""
        values = inputs[0]
        return Case(f"{name}, {values.size} valeur(s)", inputs,
                    [Output(np.full_like(values, 99))], lambda: [expected()],
                    {f"{threads} threads par bloc": partial(launch, threads=threads)
                     for threads in self.thread_counts})
