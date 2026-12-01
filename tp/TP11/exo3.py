"""Exercice 3 : diffusion simple.

    mpiexec -n 4 python exo3.py --size 1000000
"""

from __future__ import annotations

from broadcast_exercise import BroadcastExercise
from opp.mpi_exercise import run_with_mpi


class Exercise3(BroadcastExercise):
    """Vérifie la diffusion simple."""

    def broadcasts(self):
        """Une seule diffusion : la vôtre."""
        return {"votre programme": self.student}


if __name__ == "__main__":
    from student.exo3 import SimpleBroadcast

    run_with_mpi(Exercise3("3 (diffusion simple)", SimpleBroadcast()))
