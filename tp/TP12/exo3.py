"""Exercice 3 : produit matrice-vecteur, pendant les communications.

    mpiexec -n 4 python exo3.py --size 8000
"""

from __future__ import annotations

from linear_exercise import ProductExercise
from opp.mpi_exercise import run_with_mpi


class Exercise3(ProductExercise):
    """Vérifie le produit qui fait tourner les blocs de X."""


if __name__ == "__main__":
    from student.exo3 import RotatingProduct

    run_with_mpi(Exercise3("3 (produit, X en rotation)", RotatingProduct()))
