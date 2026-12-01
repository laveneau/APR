"""Exercice 2 : rotation des blocs d'un anneau.

    mpiexec -n 9 python exo2.py
"""

from __future__ import annotations

from functools import partial

from grid_data import block_at, left_matrix
from grid_exercise import GridExercise, block_problem
from opp.mpi_exercise import MpiCase, run_with_mpi


class Exercise2(GridExercise):
    """Vérifie les rotations, sur les lignes et sur les colonnes."""

    def case(self, torus, name, shape):
        """Vérifie le bloc reçu après chaque rotation."""
        row, column, width = torus.row, torus.column, torus.width
        block = block_at(left_matrix, row, column, shape)
        # l'anneau, le nombre de crans, et la place du bloc attendu
        rotations = {
            "1 cran, lignes": (torus.row_ring, 1, (row, column + 1)),
            "1 cran, colonnes": (torus.column_ring, 1, (row + 1, column)),
            "i crans, ligne i": (torus.row_ring, row, (row, column + row)),
            "j crans, colonne j": (torus.column_ring, column, (row + column, column)),
        }
        launches = {}
        for title, (ring, steps, (from_row, from_column)) in rotations.items():
            expected = block_at(left_matrix, from_row % width, from_column % width, shape)
            launches[title] = partial(self.rotate, ring, block, steps, expected)
        return MpiCase(name, launches, lambda outcome: block_problem(*outcome))

    def rotate(self, ring, block, steps, expected):
        """Votre résultat, avec le bloc attendu."""
        return self.student(ring, block, steps), expected


if __name__ == "__main__":
    from student.exo2 import RotateBlocks

    run_with_mpi(Exercise2("2 (rotation)", RotateBlocks()))
