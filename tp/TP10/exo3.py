"""Exercice 3 : la sortie d'une couche dense.

    python exo3.py
"""

from __future__ import annotations

import numpy as np

from layer_exercise import LayerExercise, blank_output, random_values
from numpy_layers import numpy_dense
from opp.cases import Case
from opp.exercise import run_as_script


class Exercise3(LayerExercise):
    """Vérifie le calcul d'une couche dense."""

    def main_case(self) -> Case:
        """Une couche de 256 entrées et 10 sorties."""
        return self.case_of("256 entrées, 10 sorties", random_values(1, self.images, 256),
                            random_values(2, 257, 10))

    def other_cases(self):
        """De petites couches, de formes différentes."""
        yield self.case_of("plus de sorties que d'entrées", random_values(3, 5, 2),
                           random_values(4, 3, 7))
        yield self.case_of("une entrée, une sortie", random_values(5, 1, 1),
                           random_values(6, 2, 1))

    def case_of(self, name: str, values: np.ndarray, weights: np.ndarray) -> Case:
        """Compare votre résultat à celui du calcul avec NumPy."""
        output = blank_output("outputs", len(values), weights.shape[1])
        return Case(name, [values, weights], [output],
                    lambda: [numpy_dense(values, weights)],
                    {"votre noyau": lambda inputs, results: self.student(*inputs, *results)})


if __name__ == "__main__":
    from student.exo3 import DenseForwardWork

    run_as_script(Exercise3("3 (couche dense)", DenseForwardWork()))
