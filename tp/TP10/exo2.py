"""Exercice 2 : le max-pooling.

    python exo2.py
"""

from __future__ import annotations

import numpy as np

from digits import SegmentDigits
from features import FILTERS
from layer_exercise import LayerExercise, blank_output, random_values
from numpy_layers import numpy_conv_relu, numpy_max_pool
from opp.cases import Case
from opp.exercise import run_as_script


class Exercise2(LayerExercise):
    """Vérifie le max-pooling."""

    def main_case(self) -> Case:
        """La convolution d'images de chiffres, avec des carrés de côté 3."""
        digits, _ = SegmentDigits(self.images, 0).training()
        return self.case_of("chiffres", numpy_conv_relu(digits, FILTERS), 3)

    def other_cases(self):
        """Des valeurs négatives, et d'autres tailles de carrés."""
        yield self.case_of("valeurs négatives", -1 - abs(random_values(1, 2, 3, 4, 10)), 2)
        yield self.case_of("plus large que haut", random_values(2, 3, 2, 3, 15), 3)
        yield self.case_of("un seul carré", random_values(3, 1, 1, 4, 4), 4)

    def case_of(self, name: str, conv: np.ndarray, pool: int) -> Case:
        """Compare votre résultat à celui du calcul avec NumPy."""
        n, count, height, width = conv.shape
        output = blank_output("result", n, count, height // pool, width // pool)
        return Case(f"{name}, carrés de {pool} x {pool}", [conv], [output],
                    lambda: [numpy_max_pool(conv, pool)],
                    {"votre noyau": lambda inputs, results:
                        self.student(*inputs, pool, *results)})


if __name__ == "__main__":
    from student.exo2 import MaxPoolWork

    run_as_script(Exercise2("2 (max-pooling)", MaxPoolWork()))
