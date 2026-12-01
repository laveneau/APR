"""Exercice 3 : GATHER, pour mélanger les tuiles d'une image.

    python exo3.py --image images/cypres.jpg --output resultat.png
"""

from __future__ import annotations

from opp.exercise import run_as_script
from opp.image_exercise import ImageExercise, pixel_case
from opp.images import pack
from tiles import tile_map


class Exercise3(ImageExercise):
    """Vérifie GATHER, avec les tuiles mélangées d'une image."""

    def image_case(self, image):
        """Les tuiles de cette image, mélangées."""
        height, width = image.shape[:2]
        source = tile_map(height, width, seed=3)
        return pixel_case("image", image, [source], lambda: pack(image)[source],
                          {"votre patron": self.launch})

    def launch(self, inputs, results):
        """Lance votre patron."""
        self.student(*inputs, *results)


if __name__ == "__main__":
    from student.exo3 import GatherWork

    run_as_script(Exercise3("3 (GATHER)", GatherWork()))
