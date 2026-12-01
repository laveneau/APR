"""Exercice 6 (bonus) : la couche ReLU.

    python exo6.py
"""

from __future__ import annotations

import numpy as np

from layer_exercise import LayerExercise, blank_output, random_values
from numpy_layers import numpy_relu, numpy_relu_backward
from opp.cases import Case
from opp.exercise import run_as_script


class Exercise6(LayerExercise):
    """Vérifie les deux calculs de ReLU."""

    def main_case(self) -> Case:
        """Une ligne de 128 valeurs par image."""
        return self.case_of("128 valeurs par image", random_values(1, self.images, 128))

    def other_cases(self):
        """Des entrées nulles, puis une seule valeur."""
        yield self.case_of("entrées nulles", np.zeros((3, 5), np.float32))
        yield self.case_of("une seule valeur", np.ones((1, 1), np.float32))

    def case_of(self, name: str, values: np.ndarray) -> Case:
        """Compare vos deux résultats à ceux du calcul avec NumPy."""
        delta = 1 + random_values(2, *values.shape)
        outputs = [blank_output("outputs", *values.shape), blank_output("result", *values.shape)]
        return Case(name, [values, delta], outputs,
                    lambda: [numpy_relu(values), numpy_relu_backward(values, delta)],
                    {"vos noyaux": self.launch})

    def launch(self, inputs, results) -> None:
        """Lance vos deux noyaux."""
        values, delta = inputs
        outputs, result = results
        self.student.forward(values, outputs)
        self.student.backward(values, delta, result)


if __name__ == "__main__":
    from student.exo6 import ReluWork

    run_as_script(Exercise6("6 (couche ReLU)", ReluWork()))
