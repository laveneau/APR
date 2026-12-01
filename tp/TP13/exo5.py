"""Exercice 5 : produit de matrices de Cannon.

    mpiexec -n 9 python exo5.py --size 3000
"""

from __future__ import annotations

from grid_exercise import ProductExercise
from opp.mpi_exercise import run_with_mpi


class Exercise5(ProductExercise):
    """Vérifie le produit de Cannon."""


if __name__ == "__main__":
    from student.exo2 import RotateBlocks
    from student.exo5 import CannonProduct

    run_with_mpi(Exercise5("5 (Cannon)", CannonProduct(RotateBlocks())))
