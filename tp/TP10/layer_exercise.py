"""Partie commune des exercices sur un noyau."""

from __future__ import annotations

import argparse

import numpy as np

from opp.cases import CaseExercise, Output
from opp.comparison import CloseValues


class CloseCells(CloseValues):
    """Pour un tableau à plusieurs dimensions."""

    def __init__(self, name: str, shape: tuple[int, ...], tolerance: float = 0.001) -> None:
        super().__init__(name + "[{}]", tolerance)
        self._shape = shape

    def place(self, index: int) -> str:
        """Les indices de cette case, dans toutes les dimensions."""
        position = np.unravel_index(index, self._shape)
        return self._place.format(", ".join(map(str, position)))


def blank_output(name: str, *shape: int) -> Output:
    """Un résultat dont aucune case n'est encore écrite : elles valent ``nan``."""
    return Output(np.full(shape, np.nan, np.float32), CloseCells(name, shape))


class LayerExercise(CaseExercise):
    """Un exercice dont les données dépendent d'un nombre d'images."""

    images = 4  # peu : le simulateur est lent

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Ajoute le nombre d'images."""
        parser.add_argument("--images", type=int, default=self.images,
                            help="nombre d'images")
        super().add_arguments(parser)

    def read_arguments(self, arguments: argparse.Namespace) -> None:
        """Retient aussi ce nombre."""
        super().read_arguments(arguments)
        self.images = arguments.images

    def describe(self) -> str:
        """Le nombre d'images."""
        return f"{self.images} images"


def random_values(seed: int, *shape: int) -> np.ndarray:
    """Des réels autour de 0, toujours les mêmes pour une même graine."""
    return np.random.default_rng(seed).normal(size=shape).astype(np.float32)
