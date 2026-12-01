"""Exercice 3 : pi avec une seule variable, protégée par un verrou.

    python exo3.py --threads 8
"""

from opp.exercise import run_as_script
from pi_exercise import PiExercise


class Exercise3(PiExercise):
    """Un calcul de pi, avec un verrou."""


if __name__ == "__main__":
    from student.exo3 import PiWithLock

    run_as_script(Exercise3("3 (une seule variable, protégée par un verrou)", PiWithLock()))
