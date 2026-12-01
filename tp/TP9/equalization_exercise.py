"""Partie commune des huit exercices : image par défaut, comparaisons et options."""

from __future__ import annotations

import argparse
from abc import abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence

import numpy as np

from hsv import numpy_split
from levels import (
    LEVELS,
    bars,
    count_levels,
    dull_image,
    equalization_table,
    equalize,
)
from opp.cases import Case, Launch, Output
from opp.comparison import CloseValues
from opp.image_exercise import ImageExercise, PixelComparison
from opp.images import pack

#: des composantes qui donnent des gris, du noir, du blanc et toutes sortes de teintes
CHANNELS = (0, 1, 90, 128, 255)


def all_shades() -> np.ndarray:
    """Une image de 25 x 5 pixels, avec toutes les combinaisons de ``CHANNELS``."""
    shades = np.stack(np.meshgrid(CHANNELS, CHANNELS, CHANNELS), axis=-1)
    return shades.reshape(5, 25, 3).astype(np.uint8)


class CloseAngles(CloseValues):
    """Pour des angles en degrés : 0 et 360 sont égaux."""

    def distance(self, result: np.ndarray, expected: np.ndarray) -> np.ndarray:
        """Le plus petit des deux écarts possibles sur le cercle."""
        distance = super().distance(result, expected)
        return np.minimum(distance, abs(360 - distance))


class CloseColors(PixelComparison):
    """Pour des pixels : une erreur d'arrondi de 1 est permise sur chaque composante."""

    def differs(self, result: np.ndarray, expected: np.ndarray) -> np.ndarray:
        """Vrai pour chaque pixel impossible, ou trop loin du pixel attendu."""
        wrong = result != result & 0xFFFFFF  # ce n'est pas un pixel
        for shift in (0, 8, 16):
            wrong |= abs(((result >> shift) & 255) - ((expected >> shift) & 255)) > 1
        return wrong


class DullImageExercise(ImageExercise):
    """Un exercice dont l'image par défaut est peu contrastée."""

    default_shape = (50, 80)  # petite : le simulateur est lent

    def create_image(self, height: int, width: int) -> np.ndarray:
        """Une image peu contrastée, de cette taille."""
        return dull_image(height, width)


class HistogramExercise(DullImageExercise):
    """L'histogramme de V."""

    def image_case(self, image: np.ndarray) -> Case:
        """L'histogramme des valeurs V de cette image."""
        return self.case_of("image", numpy_split(pack(image))[2])

    def other_cases(self) -> Iterator[Case]:
        """Des valeurs toutes égales, puis des valeurs au hasard."""
        for level in (0, LEVELS - 1):
            yield self.case_of(f"300 pixels égaux à {level}", np.full(300, level, np.int32))
        rng = np.random.default_rng(0)
        for size in (1, 257, 1500):
            values = rng.integers(0, LEVELS, size, dtype=np.int32)
            yield self.case_of(f"{size} pixel(s) au hasard", values)

    def case_of(self, name: str, value: np.ndarray) -> Case:
        """Compare votre histogramme de ces valeurs à celui de NumPy."""
        blank = np.full(LEVELS, 99, np.uint32)
        return Case(name, [value], [Output(blank, CloseValues("Niveau {}"))],
                    lambda: [count_levels(value)], self.launches(value.size))

    def to_image(self, results: Sequence[np.ndarray]) -> np.ndarray:
        """Le dessin de l'histogramme."""
        return bars(results[0])

    @abstractmethod
    def launches(self, size: int) -> Mapping[str, Launch]:
        """Les calculs à vérifier, pour ``size`` pixels."""


def sample_images() -> Iterator[tuple[str, np.ndarray]]:
    """De petites images à vérifier, avec leur nom."""
    yield "des pixels noirs et des couleurs", all_shades()
    yield "une image unie", np.full((7, 9, 3), (40, 90, 60), np.uint8)
    rng = np.random.default_rng(0)
    yield "une ligne au hasard", rng.integers(0, 200, (1, 5, 3)).astype(np.uint8)
    image = rng.integers(60, 200, (23, 41, 3)).astype(np.uint8)
    image[:, :25] = (100, 80, 90)
    yield "une image à moitié unie", image


def equalization_case(name: str, image: np.ndarray,
                      make_table: Callable[[np.ndarray], np.ndarray], launch: Launch) -> Case:
    """Le cas d'une égalisation complète.

    :param make_table: calcule avec NumPy la table attendue, à partir de V.
    """
    pixels = pack(image)
    return Case(name, [pixels],
                [Output(np.full_like(pixels, -1), CloseColors(image.shape[1]))],
                lambda: [equalize(pixels, make_table(numpy_split(pixels)[2]))],
                {"votre patron": launch})


class PlainExercise(DullImageExercise):
    """L'égalisation HE, sans paramètre."""

    def image_case(self, image: np.ndarray) -> Case:
        """L'égalisation de cette image."""
        return self.case_of("image", image)

    def other_cases(self) -> Iterator[Case]:
        """L'égalisation de petites images."""
        return (self.case_of(name, image) for name, image in sample_images())

    def case_of(self, name: str, image: np.ndarray) -> Case:
        """Compare votre image à celle du calcul avec NumPy."""
        return equalization_case(
            name, image, lambda value: equalization_table(count_levels(value)),
            lambda inputs, results: self.student(*inputs, *results))


def _strength(text: str) -> float:
    """La valeur de λ donnée dans la commande."""
    value = float(text)
    if not value >= 0:
        raise argparse.ArgumentTypeError("lambda doit être positif ou nul")
    return value


class StrengthExercise(DullImageExercise):
    """Une égalisation adoucie : plus λ est grand, moins elle modifie l'image."""

    strength = 1.0
    other_strengths: Sequence[float] = (0, 3)

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Ajoute le choix de λ."""
        super().add_arguments(parser)
        parser.add_argument("--strength", type=_strength, default=self.strength,
                            help="la valeur de lambda")

    def read_arguments(self, arguments: argparse.Namespace) -> None:
        """Retient aussi la valeur de λ."""
        super().read_arguments(arguments)
        self.strength = arguments.strength

    def image_case(self, image: np.ndarray) -> Case:
        """L'égalisation de cette image, avec la valeur de λ choisie."""
        return self.case_of("image", image, self.strength)

    def other_cases(self) -> Iterator[Case]:
        """L'égalisation de petites images, avec plusieurs valeurs de λ."""
        return (self.case_of(f"{name}, lambda = {strength}", image, strength)
                for strength in self.other_strengths for name, image in sample_images())

    @abstractmethod
    def case_of(self, name: str, image: np.ndarray, strength: float) -> Case:
        """Le cas qui traite cette image, avec cette valeur de λ."""
