"""Exercice 6 : produit de matrices de Fox.

    mpiexec -n 9 python exo6.py --size 3000
"""

from __future__ import annotations

from grid_exercise import ProductExercise
from opp.mpi_exercise import run_with_mpi


class Exercise6(ProductExercise):
    """Vérifie le produit de Fox."""


if __name__ == "__main__":
    from grid_patterns import RingBroadcast
    from student.exo2 import RotateBlocks
    from student.exo6 import FoxProduct

    run_with_mpi(Exercise6("6 (Fox)", FoxProduct(RingBroadcast(), RotateBlocks())))
