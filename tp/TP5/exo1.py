"""Exercice 1 : MAP unaire, avec un filtre sépia.

    python exo1.py --image images/cypres.jpg --output resultat.png
"""

from __future__ import annotations

import numpy as np

from opp.cases import Case, Output
from opp.exercise import run_as_script
from opp.image_exercise import ImageExercise, pixel_case
from opp.images import pack


def sepia(pixel):
    """Foncteur fourni, en entiers (coefficients multipliés par 1024)."""
    r = pixel & 255
    g = (pixel >> 8) & 255
    b = (pixel >> 16) & 255
    red = min(255, (402 * r + 787 * g + 194 * b) >> 10)
    green = min(255, (357 * r + 702 * g + 172 * b) >> 10)
    blue = min(255, (279 * r + 547 * g + 134 * b) >> 10)
    return red | (green << 8) | (blue << 16)


def numpy_sepia(pixels: np.ndarray) -> np.ndarray:
    """Le même calcul avec NumPy."""
    r, g, b = pixels & 255, (pixels >> 8) & 255, (pixels >> 16) & 255
    red = np.minimum(255, (402 * r + 787 * g + 194 * b) >> 10)
    green = np.minimum(255, (357 * r + 702 * g + 172 * b) >> 10)
    blue = np.minimum(255, (279 * r + 547 * g + 134 * b) >> 10)
    return red | (green << 8) | (blue << 16)


def double(value):
    """Un autre foncteur, pour vérifier que le patron est générique."""
    return 2 * value


class Exercise1(ImageExercise):
    """Vérifie MAP, avec le filtre sépia."""

    def image_case(self, image):
        """Le filtre sépia sur cette image."""
        return pixel_case("image", image, [], lambda: numpy_sepia(pack(image)),
                          {"votre patron": self.launch(sepia)})

    def other_cases(self):
        """Un foncteur différent, sur un tableau d'entiers."""
        source = np.arange(1500, dtype=np.int32)
        yield Case("un autre foncteur que sepia", [source], [Output(np.zeros_like(source))],
                   lambda: [2 * source], {"votre patron": self.launch(double)})

    def launch(self, functor):
        """Lance votre patron avec ce foncteur."""
        return lambda inputs, results: self.student(functor, *inputs, *results)


if __name__ == "__main__":
    from student.exo1 import UnaryMapWork

    run_as_script(Exercise1("1 (MAP unaire)", UnaryMapWork()))
