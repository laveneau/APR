"""Exercice 3 : filtre séparable, en deux passes.

    python exo3.py --image images/cypres.jpg --scale 4 --size 9
"""

from __future__ import annotations

import numpy as np
import unigpu as gpu

from filter_exercise import FilterExercise
from filters import SeparableFilter, separable_blur
from opp.exercise import run_as_script


class Exercise3(FilterExercise):
    """Le filtre est le produit d'une colonne de coefficients par une ligne."""

    def chosen_filter(self):
        """Le flou de la taille choisie, sous forme séparable."""
        return separable_blur(self.filter_size)

    def other_filters(self):
        """Des filtres séparables au hasard, et de petites images."""
        rng = np.random.default_rng(0)
        for size, shape in ((3, (13, 37)), (5, (19, 11)), (7, (5, 300))):
            row, column = rng.integers(-3, 9, (2, size)).astype(np.int32)
            yield (f"filtre séparable de taille {size}", shape,
                   SeparableFilter.product(row, column, 5))

    def launches(self, width, height, image_filter):
        """Un seul calcul, avec son tableau intermédiaire."""
        # reçoit le résultat de la première passe : 3 valeurs par pixel
        temporary = gpu.device_array(3 * width * height, np.int32)

        def launch(inputs, results):
            self.student(*inputs, temporary, *results, width, height,
                         image_filter.size, image_filter.shift)

        return {"votre patron": launch}


if __name__ == "__main__":
    from student.exo3 import SeparableFilterWork

    run_as_script(Exercise3("3 (filtre séparable)", SeparableFilterWork()))
