"""Exercice 1 : la convolution, puis ReLU.

    python exo1.py --output convolutions.png
"""

from __future__ import annotations

import argparse

import numpy as np

from digits import SIDE, SegmentDigits
from features import FILTERS
from layer_exercise import LayerExercise, blank_output, random_values
from numpy_layers import numpy_conv_relu
from opp.cases import Case
from opp.exercise import run_as_script
from opp.images import write_image


class Exercise1(LayerExercise):
    """Vérifie la convolution suivie de ReLU."""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Ajoute le choix du dessin à créer."""
        parser.add_argument("-o", "--output",
                            help="fichier où dessiner les images et leurs convolutions")
        super().add_arguments(parser)

    def read_arguments(self, arguments: argparse.Namespace) -> None:
        """Retient aussi le nom de ce dessin."""
        super().read_arguments(arguments)
        self.path = arguments.output

    def run(self, verbose: bool) -> None:
        """Dessine aussi les résultats, si c'est demandé."""
        super().run(verbose)
        if self.path:
            write_image(self.path, self.draw())

    def main_case(self) -> Case:
        """Les filtres du sujet, sur des images de chiffres."""
        self.digits, _ = SegmentDigits(self.images, 0).training()
        return self.case_of("chiffres", self.digits, FILTERS)

    def other_cases(self):
        """Des filtres au hasard, sur des images d'autres tailles."""
        yield self.case_of("image plus large que haute", random_values(1, 2, 5, 9),
                           random_values(2, 5, 3, 3))
        yield self.case_of("une seule fenêtre", random_values(3, 1, 3, 3),
                           random_values(4, 1, 3, 3))

    def case_of(self, name: str, images: np.ndarray, filters: np.ndarray) -> Case:
        """Compare votre résultat à celui du calcul avec NumPy."""
        n, height, width = images.shape
        output = blank_output("result", n, len(filters), height - 2, width - 2)
        return Case(name, [images, filters], [output],
                    lambda: [numpy_conv_relu(images, filters)],
                    {"votre noyau": lambda inputs, results: self.student(*inputs, *results)})

    def draw(self) -> np.ndarray:
        """Une ligne par image : le chiffre, puis le résultat de chaque filtre."""
        conv, = self.case.compute("votre noyau")
        cells = np.zeros((self.images, 1 + len(FILTERS), SIDE, SIDE))
        cells[:, 0] = self.digits
        cells[:, 1:, 1:-1, 1:-1] = conv / max(conv.max(), 1)
        grey = cells.transpose(0, 2, 1, 3).reshape(self.images * SIDE, -1)
        return np.repeat((grey * 255).astype(np.uint8)[:, :, None], 3, axis=2)


if __name__ == "__main__":
    from student.exo1 import ConvReluWork

    run_as_script(Exercise1("1 (convolution et ReLU)", ConvReluWork()))
