"""Exercice 6 (bonus) : une somme presque sans erreur d'arrondi.

    mpiexec -n 4 python exo6.py
"""

from __future__ import annotations

import math
from functools import partial

import numpy as np

from opp.mpi_exercise import MpiCase, MpiExercise, run_with_mpi
from ring_exercise import ring_of, sum_problem


def difficult_values(count):
    """Des nombres très grands et leurs opposés, mélangés à des petits nombres."""
    rng = np.random.default_rng(6)
    large = rng.uniform(1, 2, count) * 10.0 ** rng.integers(0, 14, count)
    return rng.permutation(np.concatenate([large, -large, rng.uniform(0, 1, count)]))


class Exercise6(MpiExercise):
    """Vérifie la somme compensée, avec des nombres difficiles à additionner."""

    values = difficult_values(1000)

    def describe(self):
        """Le nombre de valeurs."""
        return f"{len(self.values)} nombres"

    def main_case(self, comm):
        """Mille nombres difficiles à additionner."""
        return self.case(comm, "principal", self.values)

    def other_cases(self, comm):
        """De petits exemples, où une somme simple donne un résultat faux."""
        yield self.case(comm, "[1, 1e100, 1, -1e100]", np.array([1, 1e100, 1, -1e100]))
        yield self.case(comm, "[1e16, 1, -1e16]", np.array([1e16, 1, -1e16]))

    def case(self, comm, name, values):
        """Compare votre somme à celle de ``math.fsum``, qui est exacte."""
        ring = ring_of(comm)
        mine = np.array_split(values, ring.size)[ring.rank]

        return MpiCase(name, {"votre programme": lambda: self.student(ring, mine)},
                       lambda result: sum_problem(ring, result, partial(math.fsum, values)))


if __name__ == "__main__":
    from student.exo6 import CompensatedSum

    run_with_mpi(Exercise6("6 (somme compensée)", CompensatedSum()))
