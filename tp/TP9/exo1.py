"""Exercice 1 : de RGB à HSV, avec trois tableaux résultats.

    python exo1.py --image images/portrait.jpg --output valeur.png
"""

from __future__ import annotations

import numpy as np

from equalization_exercise import CloseAngles, DullImageExercise, all_shades
from hsv import numpy_split
from opp.cases import Case, Output
from opp.comparison import CloseValues
from opp.exercise import run_as_script
from opp.images import pack


class Exercise1(DullImageExercise):
    """Vérifie les trois tableaux H, S et V."""

    def image_case(self, image):
        """Les pixels de cette image."""
        return self.case_of("image", image)

    def other_cases(self):
        """Du noir, des gris et toutes sortes de couleurs."""
        yield self.case_of("toutes les nuances", all_shades())

    def case_of(self, name, image):
        """Compare vos trois tableaux à ceux du calcul avec NumPy."""
        pixels = pack(image)
        blank = np.full(pixels.size, -1, np.float32)
        outputs = [Output(blank, CloseAngles("H[{}]", 0.01)),
                   Output(blank, CloseValues("S[{}]", 0.0001)),
                   Output(blank.astype(np.int32), CloseValues("V[{}]"))]
        return Case(name, [pixels], outputs, lambda: numpy_split(pixels),
                    {"votre patron": self.launch})

    def launch(self, inputs, results):
        """Lance votre patron."""
        self.student(*inputs, *results)

    def to_image(self, results):
        """V, en niveaux de gris."""
        height, width, _ = self.image.shape
        return np.repeat(results[2].astype(np.uint8), 3).reshape(height, width, 3)



if __name__ == "__main__":
    from student.exo1 import SplitWork

    run_as_script(Exercise1("1 (de RGB à HSV)", SplitWork()))
