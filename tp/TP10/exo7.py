"""Exercice 7 (bonus) : le gradient d'une couche dense selon son entrée.

    python exo7.py
"""

from __future__ import annotations

import numpy as np

from layer_exercise import LayerExercise, blank_output, random_values
from numpy_layers import numpy_dense_backward
from opp.cases import Case
from opp.exercise import run_as_script


class Exercise7(LayerExercise):
    """Vérifie le gradient d'une couche dense selon son entrée."""

    def main_case(self) -> Case:
        """Une couche de 128 entrées et 10 sorties."""
        return self.case_of("128 entrées, 10 sorties", random_values(1, self.images, 10),
                            random_values(2, 129, 10))

    def other_cases(self):
        """De petites couches, de formes différentes."""
        yield self.case_of("plus de sorties que d'entrées", random_values(3, 5, 7),
                           random_values(4, 3, 7))
        yield self.case_of("une entrée, une sortie", random_values(5, 1, 1),
                           random_values(6, 2, 1))

    def case_of(self, name: str, delta: np.ndarray, weights: np.ndarray) -> Case:
        """Compare votre résultat à celui du calcul avec NumPy."""
        output = blank_output("result", len(delta), len(weights) - 1)
        return Case(name, [delta, weights], [output],
                    lambda: [numpy_dense_backward(delta, weights)],
                    {"votre noyau": lambda inputs, results: self.student(*inputs, *results)})


if __name__ == "__main__":
    from student.exo7 import DenseBackwardWork

    run_as_script(Exercise7("7 (gradient d'une couche dense)", DenseBackwardWork()))
