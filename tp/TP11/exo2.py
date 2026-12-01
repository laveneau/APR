"""Exercice 2 : un jeton fait le tour de l'anneau.

    mpiexec -n 4 python exo2.py --start 100
"""

from __future__ import annotations

from opp.mpi_exercise import MpiCase, MpiExercise, run_with_mpi
from ring_exercise import ring_of


class Exercise2(MpiExercise):
    """Vérifie la valeur du jeton dans chaque processus."""

    start = 100

    def add_arguments(self, parser):
        """Ajoute la valeur de départ du jeton."""
        super().add_arguments(parser)
        parser.add_argument("--start", type=int, default=self.start,
                            help="la valeur de départ du jeton")

    def read_arguments(self, arguments):
        """Retient aussi cette valeur."""
        super().read_arguments(arguments)
        self.start = arguments.start

    def describe(self):
        """La valeur de départ du jeton."""
        return f"jeton de départ : {self.start}"

    def main_case(self, comm):
        """La valeur de départ choisie."""
        return self.case(comm, "principal", self.start)

    def other_cases(self, comm):
        """Un jeton qui vaut 0 au départ."""
        yield self.case(comm, "jeton de départ 0", 0)

    def case(self, comm, name, start):
        """Compare la valeur du jeton à celle attendue pour ce processus."""
        ring = ring_of(comm)
        # le processus 0 reçoit le jeton en dernier, après toutes les additions
        last = ring.rank or ring.size - 1
        expected = start + last * (last + 1) // 2

        def launch():
            # seul le processus 0 connaît la valeur de départ
            return self.student(ring, start if ring.rank == 0 else -1000)

        def problem(result):
            if not isinstance(result, int):
                return f"votre fonction doit retourner un entier, et non {result!r}"
            return None if result == expected else f"{result} au lieu de {expected}"

        return MpiCase(name, {"votre programme": launch}, problem)


if __name__ == "__main__":
    from student.exo2 import PassToken

    run_with_mpi(Exercise2("2 (jeton)", PassToken()))
