"""Exercice 4 : la table de l'égalisation, avec un SCAN dans un seul bloc.

    python exo4.py --image images/portrait.jpg --output table.png
"""

from __future__ import annotations

import numpy as np

from equalization_exercise import DullImageExercise
from hsv import numpy_split
from levels import LEVELS, bars, count_levels, equalization_table
from opp.cases import Case, Output
from opp.comparison import CloseValues
from opp.exercise import run_as_script
from opp.images import pack


class Exercise4(DullImageExercise):
    """Vérifie la table T de l'égalisation."""

    def image_case(self, image):
        """La table de cette image."""
        return self.case_of("image", count_levels(numpy_split(pack(image))[2]))

    def other_cases(self):
        """Des histogrammes avec un seul niveau, au hasard ou réels."""
        for level in (0, LEVELS - 1):
            yield self.case_of(f"des pixels tous égaux à {level}",
                               count_levels(np.full(50, level)))
        rng = np.random.default_rng(0)
        yield self.case_of("histogramme au hasard",
                           rng.integers(0, 1000, LEVELS, dtype=np.uint32))
        yield self.case_of("histogramme réel (utile pour l'exercice 8)",
                           rng.random(LEVELS, np.float32))

    def case_of(self, name, histogram):
        """Compare votre table à celle du calcul avec NumPy."""
        blank = np.full(LEVELS, -1, np.float32)
        return Case(name, [histogram], [Output(blank, CloseValues("T({})", 0.01))],
                    lambda: [equalization_table(histogram)], {"votre patron": self.launch})

    def launch(self, inputs, results):
        """Lance votre patron."""
        self.student(*inputs, *results)

    def to_image(self, results):
        """Le dessin de la table."""
        return bars(results[0])



if __name__ == "__main__":
    from student.exo4 import TransformWork

    run_as_script(Exercise4("4 (table de l'égalisation)", TransformWork()))
