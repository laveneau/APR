"""Exercice 3 : échange des blocs (i, j) et (j, i).

    mpiexec -n 9 python exo3.py
"""

from __future__ import annotations

from grid_data import block_at, left_matrix
from grid_exercise import GridExercise, block_problem
from opp.mpi_exercise import MpiCase, run_with_mpi


class Exercise3(GridExercise):
    """Vérifie la transposition par blocs."""

    def case(self, torus, name, shape):
        """Vérifie que P(i, j) a reçu le bloc de P(j, i)."""
        block = block_at(left_matrix, torus.row, torus.column, shape)
        expected = block_at(left_matrix, torus.column, torus.row, shape)
        return MpiCase(name, {"votre programme": lambda: self.student(torus, block)},
                       lambda result: block_problem(result, expected))


if __name__ == "__main__":
    from student.exo3 import TransposeBlocks

    run_with_mpi(Exercise3("3 (échange de blocs)", TransposeBlocks()))
