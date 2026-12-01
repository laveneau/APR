"""Exercice 4 : système triangulaire, calculer puis transmettre.

    mpiexec -n 4 python exo4.py --size 8000
"""

from __future__ import annotations

from linear_exercise import SolverExercise
from opp.mpi_exercise import run_with_mpi


class Exercise4(SolverExercise):
    """Vérifie la première résolution."""


if __name__ == "__main__":
    from student.exo4 import SimpleSolver

    run_with_mpi(Exercise4("4 (système, calculer puis transmettre)", SimpleSolver()))
