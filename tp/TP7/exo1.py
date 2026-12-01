"""Exercice 1 : la réduction du cours, avec 1024 threads par bloc.

    python exo1.py --image images/cypres.jpg --output resultat.png
"""

from __future__ import annotations

from opp.exercise import run_as_script
from reduce_exercise import ReduceExercise


class Exercise1(ReduceExercise):
    """Un thread par valeur ; l'ordre des opérandes doit être respecté."""


if __name__ == "__main__":
    from student.exo1 import TreeReduceWork

    run_as_script(Exercise1("1 (réduction du cours)", TreeReduceWork()))
