"""Exercice 2 : pi avec une case de résultat par thread.

    python exo2.py --threads 8
"""

from opp.exercise import run_as_script
from pi_exercise import PiExercise


class Exercise2(PiExercise):
    """Un calcul de pi, sans verrou."""


if __name__ == "__main__":
    from student.exo2 import PiWithCells

    run_as_script(Exercise2("2 (une case de résultat par thread)", PiWithCells()))
