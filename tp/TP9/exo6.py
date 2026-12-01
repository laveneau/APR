"""Exercice 6 : (bonus) l'égalisation sans calculer H ni S.

    python exo6.py --image images/portrait.jpg --output resultat.png
"""

from __future__ import annotations

from equalization_exercise import PlainExercise
from opp.exercise import run_as_script


class Exercise6(PlainExercise):
    """Le même résultat que l'exercice 5, avec moins de lectures et d'écritures."""



if __name__ == "__main__":
    from student.exo6 import FastEqualizerWork

    run_as_script(Exercise6("6 (égalisation sans H ni S)", FastEqualizerWork()))
