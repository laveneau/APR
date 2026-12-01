"""Exercice 2 : produit matrice-vecteur, après avoir rassemblé X.

    mpiexec -n 4 python exo2.py --size 8000
"""

from __future__ import annotations

from linear_exercise import ProductExercise
from opp.mpi_exercise import run_with_mpi


class Exercise2(ProductExercise):
    """Vérifie le produit qui rassemble tout X."""


if __name__ == "__main__":
    from student.exo2 import GatherProduct

    run_with_mpi(Exercise2("2 (produit, X rassemblé)", GatherProduct()))
