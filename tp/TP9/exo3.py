"""Exercice 3 : un histogramme par bloc, en mémoire partagée.

    python exo3.py --image images/portrait.jpg --blocks 64 1024 16384
"""

from __future__ import annotations

import argparse
from functools import partial

from equalization_exercise import HistogramExercise
from opp.exercise import run_as_script
from opp.gpu import DEFAULT_THREADS, nb_blocks


def positive(text):
    """Le nombre de blocs donné dans la commande."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("il faut au moins un bloc")
    return value


class Exercise3(HistogramExercise):
    """Essaie plusieurs nombres de blocs, jusqu'à une valeur par thread."""

    chosen = ()

    def add_arguments(self, parser):
        """Ajoute le choix des nombres de blocs."""
        super().add_arguments(parser)
        parser.add_argument("--blocks", type=positive, nargs="+", default=self.chosen,
                            help="les nombres de blocs à essayer"
                                 " (par défaut : 5 au plus, selon la taille de l'image)")

    def read_arguments(self, arguments):
        """Retient aussi ces nombres de blocs."""
        super().read_arguments(arguments)
        self.chosen = arguments.blocks

    def block_counts(self, size):
        """Cinq nombres de blocs au plus, adaptés à cette taille."""
        most = nb_blocks(size, DEFAULT_THREADS)
        return [most >> shift for shift in (8, 6, 4, 2, 0) if most >> shift]

    def launches(self, size):
        """Un calcul par nombre de blocs."""

        def launch(inputs, results, blocks):
            self.student(*inputs, *results, blocks)

        return {f"{blocks} bloc(s)": partial(launch, blocks=blocks)
                for blocks in self.chosen or self.block_counts(size)}



if __name__ == "__main__":
    from student.exo3 import BlockHistogramWork

    run_as_script(Exercise3("3 (histogramme par blocs)", BlockHistogramWork()))
