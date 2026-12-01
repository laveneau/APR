"""Partie commune des TP sur des images : options, lecture, écriture et vérification."""

from __future__ import annotations

import argparse
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from opp.cases import Case, CaseExercise, Launch, Output
from opp.comparison import Comparison
from opp.exercise import StudentWork
from opp.images import pack, read_image, unpack, write_image

__all__ = ["ImageExercise", "ImageFiles", "PixelComparison", "pixel_case",
           "synthetic_image"]

#: une valeur impossible pour un pixel : celle des pixels qui n'ont pas été écrits
UNWRITTEN = -1


def synthetic_image(height: int, width: int) -> np.ndarray:
    """Un dégradé."""
    y, x = np.mgrid[0:height, 0:width]
    return np.stack([x * 255 // width, y * 255 // height, (x + y) % 256], -1).astype(np.uint8)


class PixelComparison(Comparison):
    """Pour un tableau de pixels, rangés comme avec :func:`opp.images.pack`."""

    mistakes = "pixels faux"

    def __init__(self, width: int) -> None:
        self._width = width

    def place(self, index: int) -> str:
        """Les coordonnées du pixel."""
        y, x = divmod(index, self._width)
        return f"Pixel x = {x}, y = {y}"

    def show(self, value: Any) -> str:
        """Les trois couleurs du pixel, ou « (rien) » s'il n'est pas écrit."""
        if value == UNWRITTEN:
            return "(rien)"
        return str(tuple(unpack(np.array([value]), 1, 1).ravel().tolist()))


def pixel_case(name: str, image: np.ndarray, others: Sequence[np.ndarray],
               expected: Callable[[], np.ndarray], launches: Mapping[str, Launch]) -> Case:
    """Un cas dont le seul résultat est un tableau de pixels.

    Ses données sont les pixels de l'image, puis les tableaux ``others``.
    """
    pixels = pack(image)
    output = Output(np.full_like(pixels, UNWRITTEN), PixelComparison(image.shape[1]))
    return Case(name, [pixels, *others], [output], lambda: [expected()], launches)


class ImageFiles:
    """Les options qui choisissent l'image à traiter, et le fichier à écrire.

    :param height: la hauteur de l'image calculée, s'il n'y a pas de fichier à lire.
    :param width: sa largeur.
    :param create: calcule cette image (paramètres : hauteur, largeur).
    """

    def __init__(self, height: int, width: int,
                 create: Callable[[int, int], np.ndarray]) -> None:
        self._source: str | None = None
        self._output: str | None = None
        self._height, self._width = height, width
        self._create = create

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Ajoute les fichiers à utiliser et la taille de l'image calculée."""
        parser.add_argument("-i", "--image", help="image à traiter (sinon : une image calculée)")
        parser.add_argument("-o", "--output", help="fichier où écrire l'image obtenue")
        parser.add_argument("--width", type=int, default=self._width,
                            help="largeur de l'image calculée")
        parser.add_argument("--height", type=int, default=self._height,
                            help="hauteur de l'image calculée")

    def read_arguments(self, arguments: argparse.Namespace) -> None:
        """Retient les fichiers et la taille demandés."""
        self._source, self._output = arguments.image, arguments.output
        self._height, self._width = arguments.height, arguments.width

    def load(self) -> np.ndarray:
        """L'image (hauteur, largeur, 3)."""
        return (read_image(self._source) if self._source
                else self._create(self._height, self._width))

    def save(self, image: Callable[[], np.ndarray]) -> None:
        """Écrit l'image que calcule ``image``, si un fichier a été choisi."""
        if self._output:
            write_image(self._output, image())


class ImageExercise(CaseExercise):
    """Un exercice qui traite une image."""

    #: (hauteur, largeur) de l'image calculée ; pas un multiple de la taille des blocs
    default_shape = (451, 602)

    def __init__(self, name: str, student: StudentWork,
                 output: Callable[[str], None] = print) -> None:
        super().__init__(name, student, output)
        self._files = ImageFiles(*self.default_shape, self.create_image)

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Ajoute les options des images à celles des exercices sur GPU."""
        self._files.add_arguments(parser)
        super().add_arguments(parser)

    def read_arguments(self, arguments: argparse.Namespace) -> None:
        """Lit les options des images, puis celles du GPU."""
        self._files.read_arguments(arguments)
        super().read_arguments(arguments)

    def run(self, verbose: bool) -> None:
        """Lance les calculs, puis écrit l'image obtenue si c'est demandé."""
        super().run(verbose)
        self._files.save(self._output_image)

    def describe(self) -> str:
        """La taille de l'image, affichée avec les durées."""
        height, width, _ = self.image.shape
        return f"{width} x {height} pixels"

    def create_image(self, height: int, width: int) -> np.ndarray:
        """L'image utilisée s'il n'y a pas de fichier à lire."""
        return synthetic_image(height, width)

    def load_image(self) -> np.ndarray:
        """L'image à traiter : celle du fichier, ou une image calculée."""
        return self._files.load()

    def main_case(self) -> Case:
        """Le cas de l'image choisie en ligne de commande."""
        self.image = self.load_image()
        return self.image_case(self.image)

    def to_image(self, results: Sequence[np.ndarray]) -> np.ndarray:
        """L'image (hauteur, largeur, 3) que représentent ces résultats."""
        height, width, _ = self.image.shape
        return unpack(results[0], height, width)

    @abstractmethod
    def image_case(self, image: np.ndarray) -> Case:
        """Le cas qui traite cette image."""

    def _output_image(self) -> np.ndarray:
        """L'image obtenue par le premier calcul du cas principal."""
        return self.to_image(self.case.compute(next(iter(self.case.launches))))
