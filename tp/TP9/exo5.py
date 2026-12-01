"""Exercice 5 : l'égalisation complète, en enchaînant des patrons.

    python exo5.py --image images/portrait.jpg --output resultat.png
"""

from __future__ import annotations

from equalization_exercise import PlainExercise
from opp.exercise import run_as_script


class Exercise5(PlainExercise):
    """Avec les tableaux H, S et V."""



if __name__ == "__main__":
    from student.exo5 import EqualizerWork

    run_as_script(Exercise5("5 (égalisation)", EqualizerWork()))
