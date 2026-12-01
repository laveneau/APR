"""Benchmark des TP MPI : les mêmes calculs avec plusieurs nombres de processus.

Les mesures sont faites par un autre programme, lancé avec ``mpiexec`` pour chaque
nombre de processus : voir :func:`opp.mpi_measures.print_measures`.

Avec plusieurs processus, BLAS n'utilise qu'un thread par processus, sauf avec
l'option ``--blas-threads``. Elle est utile s'il y a un seul processus par machine.
La référence, avec un seul processus, peut utiliser tous les cœurs : c'est elle qu'il
faut battre.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from typing import Any

from opp.chrono import format_duration
from opp.mpi_launch import launch

__all__ = ["MARK", "Measures", "compare_processes", "read_measures"]

#: le début de la ligne qui contient les mesures
MARK = "MESURES "

#: les variables qui règlent le nombre de threads, selon la version de BLAS
BLAS_VARIABLES = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                  "OMP_NUM_THREADS")

#: les mesures d'un exercice : son titre, et la durée de chacun de ses programmes
Measures = Mapping[str, Any]


def read_measures(output: str) -> list[Measures]:
    """Les mesures de chaque exercice, dans les messages d'un programme."""
    for line in output.splitlines():
        if line.startswith(MARK):
            exercises: list[Measures] = json.loads(line.removeprefix(MARK))
            return exercises
    raise ValueError("le programme n'a pas affiché ses mesures")


def compare_processes(module: str, *defaults: str, counts: Sequence[int] = (1, 2, 4),
                      argv: Sequence[str] | None = None) -> int:
    """Lance ``module`` avec chaque nombre de processus, et affiche les durées.

    :param defaults: des options de ``module`` ; celles de la ligne de commande
        les remplacent.
    :param counts: les nombres de processus, si ``--processes`` n'est pas utilisée.
    :return: le code de sortie.
    """
    parser = argparse.ArgumentParser(
        description="Mesure vos programmes. Les autres options sont celles des exercices.",
        allow_abbrev=False)
    parser.add_argument("--processes", type=int, nargs="+", default=counts,
                        help="les nombres de processus à essayer")
    parser.add_argument("--blas-threads", type=int, default=1,
                        help="threads BLAS par processus, s'il y a plusieurs processus")
    options, others = parser.parse_known_args(argv)
    limited = dict.fromkeys(BLAS_VARIABLES, str(options.blas_threads))
    results = []
    for processes in options.processes:
        result = launch(processes, "-m", module, *defaults, *others,
                        environment=limited if processes > 1 else {})
        if result.returncode:
            print(result.stdout + result.stderr)
            return 1
        results.append(read_measures(result.stdout))
    for measures in zip(*results, strict=True):
        _show(options.processes, measures)
    return 0


def _show(processes: Sequence[int], measures: Sequence[Measures]) -> None:
    """Les durées d'un exercice : une colonne par nombre de processus."""
    title, durations = measures[0]["title"], measures[0]["durations"]
    if durations is None:
        print(f"{title} : à écrire")
        return
    print(title)
    print(f"  {'processus':<25}" + "".join(f"{count:>11}" for count in processes))
    for name in durations:
        values = (format_duration(column["durations"][name]) for column in measures)
        print(f"  {name:<25}" + "".join(f"{value:>11}" for value in values))
