"""Exercice 1 : filtre d'image, avec une grille à une dimension.

    python exo1.py --image images/cypres.jpg --filter contours --output resultat.png
"""

from __future__ import annotations

from filter_exercise import AnyFilterExercise
from opp.exercise import run_as_script


class Exercise1(AnyFilterExercise):
    """Vérifie un filtre quelconque, calculé en une passe."""

    def launches(self, width, height, image_filter):
        """Un seul calcul : votre patron."""

        def launch(inputs, results):
            self.student(*inputs, *results, width, height,
                         image_filter.size, image_filter.shift)

        return {"votre patron": launch}


if __name__ == "__main__":
    from student.exo1 import LinearFilterWork

    run_as_script(Exercise1("1 (grille à une dimension)", LinearFilterWork()))
