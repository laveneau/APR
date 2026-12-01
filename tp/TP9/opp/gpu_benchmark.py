"""Benchmark des TP sur GPU : NumPy, puis le travail de l'étudiant."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from opp.benchmark import Benchmark
from opp.exercise import configure
from opp.gpu_exercise import GpuExercise

__all__ = ["compare_with_numpy"]


def compare_with_numpy(exercises: Sequence[GpuExercise], *defaults: str) -> None:
    """Compare chaque exercice écrit au même calcul avec NumPy.

    Les options de la ligne de commande sont celles des exercices ; elles
    remplacent les options ``defaults``.
    """
    benchmark = Benchmark()
    for exercise in exercises:
        configure(exercise, [*defaults, *sys.argv[1:]])
        title = f"Exercice {exercise.name}"
        if not exercise.student.is_implemented():
            print(f"{title} : à écrire")
            continue
        exercise.prepare()
        benchmark.compare(f"{title}, {exercise.describe()}",
                          exercise.candidates())
