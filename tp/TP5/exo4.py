"""Exercice 4 : SCATTER, pour mélanger les tuiles d'une image.

    python exo4.py --image images/cypres.jpg --output resultat.png
"""

from __future__ import annotations

import numpy as np

from opp.exercise import run_as_script
from opp.image_exercise import ImageExercise, pixel_case
from opp.images import pack
from tiles import tile_map


class Exercise4(ImageExercise):
    """Vérifie SCATTER, avec les tuiles mélangées d'une image."""

    def image_case(self, image):
        """Les tuiles de cette image, mélangées autrement."""
        height, width = image.shape[:2]
        target = tile_map(height, width, seed=4)

        def expected():
            result = np.empty_like(target)
            result[target] = pack(image)
            return result

        return pixel_case("image", image, [target], expected,
                          {"votre patron": self.launch})

    def launch(self, inputs, results):
        """Lance votre patron."""
        self.student(*inputs, *results)


if __name__ == "__main__":
    from student.exo4 import ScatterWork

    run_as_script(Exercise4("4 (SCATTER)", ScatterWork()))
