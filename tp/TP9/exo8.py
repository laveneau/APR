"""Exercice 8 : (bonus) la méthode WHE.

    python exo8.py --image images/gorge.jpg --strength 100 --output resultat.png
"""

from __future__ import annotations

from equalization_exercise import StrengthExercise, equalization_case
from levels import equalization_table, weighted_histogram
from opp.exercise import run_as_script

MIN_WIDTH = 4  # pour que chaque pixel ait un voisin à deux colonnes de distance


class Exercise8(StrengthExercise):
    """Vérifie l'égalisation de la méthode WHE."""

    strength = 100.0
    other_strengths = (0, 1000)

    def case_of(self, name, image, strength):
        """Compare votre image à celle du calcul avec NumPy."""
        width = image.shape[1]
        if width < MIN_WIDTH:
            raise ValueError(f"l'image doit avoir une largeur d'au moins {MIN_WIDTH} pixels")

        def make_table(value):
            return equalization_table(weighted_histogram(value, width, strength))

        return equalization_case(
            name, image, make_table,
            lambda inputs, results: self.student(*inputs, *results, width, strength))



if __name__ == "__main__":
    from student.exo8 import WeightedEqualizerWork

    run_as_script(Exercise8("8 (méthode WHE)", WeightedEqualizerWork()))
