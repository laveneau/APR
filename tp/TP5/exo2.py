"""Exercice 2 : MAP binaire, avec un effet vignette.

    python exo2.py --image images/cypres.jpg --output resultat.png
"""

from __future__ import annotations

import numpy as np

from opp.cases import Case, Output
from opp.exercise import run_as_script
from opp.image_exercise import ImageExercise, pixel_case
from opp.images import pack

BORDER = 8


def vignette(pixel, on_border):
    """Foncteur fourni : du blanc sur les bords, le pixel ailleurs."""
    if on_border != 0:
        return 0xFFFFFF
    return pixel


def subtract(a, b):
    """Une opération qui n'est pas commutative."""
    return a - b


def border_mask(height: int, width: int) -> np.ndarray:
    """1 sur les bords des 9 tuiles (3 x 3) de l'image, 0 ailleurs."""
    def near(size: int) -> np.ndarray:
        position, tile = np.arange(size), max(1, size // 3)
        return (position % tile < BORDER) | (position % tile >= tile - BORDER)

    return (near(height)[:, None] | near(width)[None, :]).astype(np.int32).ravel()


class Exercise2(ImageExercise):
    """Vérifie MAP binaire, avec une image et un masque."""

    def image_case(self, image):
        """Un bord blanc autour de cette image."""
        mask = border_mask(*image.shape[:2])
        return pixel_case("image", image, [mask],
                          lambda: np.where(mask, 0xFFFFFF, pack(image)),
                          {"votre patron": self.launch(vignette)})

    def other_cases(self):
        """Une soustraction : l'ordre des deux tableaux compte."""
        left, right = np.arange(1500, dtype=np.int32), np.full(1500, 7, np.int32)
        yield Case("soustraction (attention à l'ordre des paramètres)", [left, right],
                   [Output(np.zeros_like(left))], lambda: [left - right],
                   {"votre patron": self.launch(subtract)})

    def launch(self, functor):
        """Lance votre patron avec ce foncteur."""
        return lambda inputs, results: self.student(functor, *inputs, *results)


if __name__ == "__main__":
    from student.exo2 import BinaryMapWork

    run_as_script(Exercise2("2 (MAP binaire)", BinaryMapWork()))
