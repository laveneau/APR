"""Exercice 5 : système triangulaire, transmettre puis calculer.

    mpiexec -n 4 python exo5.py --size 8000
"""

from __future__ import annotations

from linear_exercise import SolverExercise
from opp.mpi_exercise import run_with_mpi


class Exercise5(SolverExercise):
    """Vérifie la résolution qui transmet chaque bloc avant de l'utiliser."""


if __name__ == "__main__":
    from student.exo5 import ForwardingSolver

    run_with_mpi(Exercise5("5 (système, transmettre puis calculer)", ForwardingSolver()))
