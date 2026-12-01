"""Les mesures d'un TP MPI, pour :func:`opp.mpi_benchmark.compare_processes`."""

from __future__ import annotations

import json
from collections.abc import Sequence

from opp.exercise import configure
from opp.mpi_benchmark import MARK, Measures
from opp.mpi_exercise import MpiExercise

__all__ = ["print_measures"]


def print_measures(exercises: Sequence[MpiExercise], argv: Sequence[str] | None = None) -> None:
    """Mesure chaque exercice écrit. Le processus 0 affiche toutes les durées."""
    results: list[Measures] = []
    for exercise in exercises:
        configure(exercise, argv)
        title = f"Exercice {exercise.name}"
        if exercise.student.is_implemented():
            results.append({"title": f"{title}, {exercise.describe()}",
                            "durations": exercise.measures()})
        else:
            results.append({"title": title, "durations": None})
    if exercises[0].comm.Get_rank() == 0:
        print(MARK + json.dumps(results), flush=True)
