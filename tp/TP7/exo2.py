"""Exercice 2 : moins de threads, chacun avec des valeurs consécutives.

    python exo2.py --image images/cypres.jpg --output resultat.png
"""

from __future__ import annotations

from opp.exercise import run_as_script
from reduce_exercise import ThreadsExercise


class Exercise2(ThreadsExercise):
    """L'ordre des opérandes doit toujours être respecté."""


if __name__ == "__main__":
    from student.exo2 import ConsecutiveReduceWork

    run_as_script(Exercise2("2 (valeurs consécutives)", ConsecutiveReduceWork()))
