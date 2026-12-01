"""Exercice 3 : une réduction par warp, puis la fusion des warps.

    python exo3.py --image images/cypres.jpg --output resultat.png
"""

from __future__ import annotations

from opp.exercise import run_as_script
from reduce_exercise import ThreadsExercise


class Exercise3(ThreadsExercise):
    """L'ordre des opérandes doit toujours être respecté."""


if __name__ == "__main__":
    from student.exo3 import WarpReduceWork

    run_as_script(Exercise3("3 (warps, puis fusion)", WarpReduceWork()))
