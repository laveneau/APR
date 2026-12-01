"""Exercice 5 : calculer pi avec tous les processus.

    mpiexec -n 4 python exo5.py --size 100000000
"""

from __future__ import annotations

from functools import partial

from opp.mpi_exercise import MpiCase, run_with_mpi
from pi_sum import midpoint_sum
from ring_exercise import SizedExercise, ring_of, sum_problem


class Exercise5(SizedExercise):
    """Vérifie le calcul de π, et le partage des termes."""

    def describe(self):
        """Le nombre de termes."""
        return f"{self.size} termes"

    def main_case(self, comm):
        """Le nombre de termes choisi."""
        return self.case(comm, self.size)

    def other_cases(self, comm):
        """Peu de termes : certains processus peuvent ne pas en avoir."""
        for terms in (10, 1):  # les parts ne sont pas égales, et peuvent être vides
            yield self.case(comm, terms)

    def case(self, comm, terms):
        """Vérifie la somme, et le nombre de termes de ce processus."""
        ring = ring_of(comm)

        def launch():
            counts = []

            def observed(start, stop, total):
                counts.append(stop - start)
                return midpoint_sum(start, stop, total)

            return self.student(ring, terms, observed), counts

        def problem(outcome):
            result, counts = outcome
            least, rest = divmod(terms, ring.size)
            if sum(counts) not in (least, least + bool(rest)):
                return f"ce processus calcule {sum(counts)} terme(s) sur {terms}"
            return sum_problem(ring, result, partial(midpoint_sum, 0, terms, terms))

        return MpiCase(f"{terms} termes", {"votre programme": launch}, problem)


if __name__ == "__main__":
    from student.exo5 import PiOnRing

    run_with_mpi(Exercise5("5 (pi)", PiOnRing()))
