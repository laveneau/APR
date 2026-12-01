"""Exercice 7 (bonus) : produit de matrices de Snyder.

    mpiexec -n 9 python exo7.py --size 3000
"""

from __future__ import annotations

from grid_exercise import ProductExercise
from opp.mpi_exercise import run_with_mpi


class Exercise7(ProductExercise):
    """Vérifie le produit de Snyder."""


if __name__ == "__main__":
    from grid_patterns import RingSum
    from student.exo2 import RotateBlocks
    from student.exo3 import TransposeBlocks
    from student.exo7 import SnyderProduct

    product = SnyderProduct(TransposeBlocks(), RingSum(), RotateBlocks())
    run_with_mpi(Exercise7("7 (Snyder)", product))
