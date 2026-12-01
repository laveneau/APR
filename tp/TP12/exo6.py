"""Exercice 6 (bonus) : système triangulaire, avec une répartition cyclique.

    mpiexec -n 4 python exo6.py --size 8000 --blocks 16 64 256
"""

from __future__ import annotations

import argparse
from functools import partial

import numpy as np

from linear_data import lower_rows, vector
from linear_exercise import LinearExercise, multiple, read_only, ring_on, vector_problem
from opp.mpi_exercise import MpiCase, run_with_mpi


def block_size(text):
    """Le nombre de lignes par bloc donné dans la commande."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("un bloc a au moins une ligne")
    return value


def cyclic_rows(ring, size, block):
    """Les numéros des lignes de ce processus : les blocs sont distribués tour à tour."""
    rows = np.arange(size)
    return rows[rows // block % ring.size == ring.rank]


class Exercise6(LinearExercise):
    """Vérifie la résolution cyclique, avec plusieurs tailles de blocs."""

    blocks = (16, 64, 256)

    def add_arguments(self, parser):
        """Ajoute le choix des tailles de blocs."""
        super().add_arguments(parser)
        parser.add_argument("--blocks", type=block_size, nargs="+", default=self.blocks,
                            help="les nombres de lignes par bloc à essayer")

    def read_arguments(self, arguments):
        """Retient aussi ces tailles."""
        super().read_arguments(arguments)
        self.blocks = arguments.blocks

    def rounded(self, comm, size):
        """Une taille qui convient à toutes les tailles de blocs."""
        return multiple(size, comm.Get_size() * int(np.lcm.reduce(self.blocks)))

    def other_cases(self, comm):
        """Des blocs de 1 ou 3 lignes."""
        for block in (1, 3):
            size = 4 * block * comm.Get_size()
            yield self.cyclic_case(comm, f"taille {size}", size, [block])

    def case(self, comm, name, size):
        """Les tailles de blocs choisies."""
        return self.cyclic_case(comm, name, size, self.blocks)

    def cyclic_case(self, comm, name, size, blocks):
        """Vérifie les valeurs de X, pour chacune de ces tailles de blocs."""
        ring = ring_on(comm)
        launches = {}
        for block in blocks:
            mine = cyclic_rows(ring, size, block)
            rows = read_only(lower_rows(mine, size))
            b = read_only(rows @ vector(np.arange(size)))
            launches[f"blocs de {block}"] = partial(self.solve, ring, rows, b, block, mine)

        def problem(outcome):
            result, mine = outcome
            return vector_problem(result, vector(mine), "Valeur {} de ce processus")

        return MpiCase(name, launches, problem)

    def solve(self, ring, rows, b, block, mine):
        """Votre résultat, avec les numéros des lignes de ce processus."""
        return self.student(ring, rows, b, block), mine


if __name__ == "__main__":
    from student.exo6 import CyclicSolver

    run_with_mpi(Exercise6("6 (système, répartition cyclique)", CyclicSolver()))
