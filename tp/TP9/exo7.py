"""Exercice 7 : (bonus) la méthode AHE.

    python exo7.py --image images/gorge.jpg --strength 2 --output resultat.png
"""

from __future__ import annotations

from equalization_exercise import StrengthExercise, equalization_case
from levels import blended_table, count_levels
from opp.exercise import run_as_script


class Exercise7(StrengthExercise):
    """Vérifie l'égalisation de la méthode AHE."""

    def case_of(self, name, image, strength):
        """Compare votre image à celle du calcul avec NumPy."""
        return equalization_case(
            name, image, lambda value: blended_table(count_levels(value), strength),
            lambda inputs, results: self.student(*inputs, *results, strength))



if __name__ == "__main__":
    from student.exo7 import BlendedEqualizerWork

    run_as_script(Exercise7("7 (méthode AHE)", BlendedEqualizerWork()))
