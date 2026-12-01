"""Exercice 2 : le même filtre, avec une grille à deux dimensions.

Le lanceur compare plusieurs formes de blocs, toutes de 256 threads :

    python exo2.py --image images/cypres.jpg --scale 4 --size 3
"""

from __future__ import annotations

from functools import partial

from filter_exercise import AnyFilterExercise
from opp.exercise import run_as_script

#: (largeur, hauteur) des blocs
SHAPES = [(256, 1), (64, 4), (32, 8), (16, 16), (8, 32), (4, 64), (1, 256)]


class Exercise2(AnyFilterExercise):
    """Vérifie le même filtre avec plusieurs formes de blocs."""

    def launches(self, width, height, image_filter):
        """Un calcul par forme de bloc."""

        def launch(inputs, results, shape):
            self.student(*inputs, *results, width, height,
                         image_filter.size, image_filter.shift, shape)

        return {f"blocs de {shape[0]} x {shape[1]}": partial(launch, shape=shape)
                for shape in SHAPES}


if __name__ == "__main__":
    from student.exo2 import BlockFilterWork

    run_as_script(Exercise2("2 (grille à deux dimensions)", BlockFilterWork()))
