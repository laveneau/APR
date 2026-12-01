"""Exercice 4 : une réduction pour les opérations commutatives.

    python exo4.py --image images/cypres.jpg --output resultat.png
"""

from __future__ import annotations

from operations import COMMUTATIVE
from opp.exercise import run_as_script
from reduce_exercise import ThreadsExercise


class Exercise4(ThreadsExercise):
    """Le seul exercice où l'on peut changer l'ordre des opérandes."""

    operations = COMMUTATIVE


if __name__ == "__main__":
    from student.exo4 import CommutativeReduceWork

    run_as_script(Exercise4("4 (opération commutative)", CommutativeReduceWork()))
