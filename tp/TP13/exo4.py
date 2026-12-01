"""Exercice 4 : produit de matrices, version simple.

    mpiexec -n 9 python exo4.py --size 3000
"""

from __future__ import annotations

from grid_exercise import ProductExercise
from opp.mpi_exercise import run_with_mpi


class Exercise4(ProductExercise):
    """Vérifie le produit par diffusions."""


if __name__ == "__main__":
    from grid_patterns import RingBroadcast
    from student.exo4 import SimpleProduct

    run_with_mpi(Exercise4("4 (version simple)", SimpleProduct(RingBroadcast())))
