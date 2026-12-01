"""Partie commune des trois exercices : choix du filtre, image et vérifications."""

from __future__ import annotations

import argparse
from abc import abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import numpy as np

from filters import FILTERS, Filter, apply_filter, blur
from opp.cases import Case, Launch
from opp.image_exercise import ImageExercise, pixel_case
from opp.images import pack


class FilterExercise(ImageExercise):
    """Un filtre sur une image ; une sous-classe choisit les filtres."""

    default_shape = (97, 130)  # petite : le simulateur est lent
    filter_size = 5
    scale = 1

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Ajoute la taille du flou et celle de l'image."""
        super().add_arguments(parser)
        parser.add_argument("--size", type=int, choices=(1, 3, 5, 7, 9, 11),
                            default=self.filter_size, help="largeur du flou (par défaut : 5)")
        parser.add_argument("--scale", type=int, default=self.scale,
                            help="répète l'image SCALE fois dans chaque direction")

    def read_arguments(self, arguments: argparse.Namespace) -> None:
        """Retient aussi ces deux tailles."""
        super().read_arguments(arguments)
        self.filter_size, self.scale = arguments.size, arguments.scale

    def load_image(self) -> np.ndarray:
        """L'image choisie, répétée dans les deux directions."""
        return np.tile(super().load_image(), (self.scale, self.scale, 1))

    def image_case(self, image: np.ndarray) -> Case:
        """Le filtre choisi, sur cette image."""
        return self.case_of("image", image, self.chosen_filter())

    def other_cases(self) -> Iterator[Case]:
        """D'autres filtres, sur de petites images, dont une plus étroite que les blocs."""
        for name, (height, width), image_filter in self.other_filters():
            rng = np.random.default_rng(height)
            image = rng.integers(0, 256, (height, width, 3)).astype(np.uint8)
            yield self.case_of(f"{name}, image de {width} x {height}", image, image_filter)

    def case_of(self, name: str, image: np.ndarray, image_filter: Filter) -> Case:
        """Compare votre image à celle du calcul avec NumPy."""
        height, width, _ = image.shape
        return pixel_case(name, image, image_filter.arrays,
                          lambda: pack(apply_filter(image, image_filter)),
                          self.launches(width, height, image_filter))

    @abstractmethod
    def chosen_filter(self) -> Filter:
        """Le filtre choisi par les options."""

    @abstractmethod
    def other_filters(self) -> Iterable[tuple[str, tuple[int, int], Any]]:
        """Nom, (hauteur, largeur) de l'image et filtre de chaque autre cas."""

    @abstractmethod
    def launches(self, width: int, height: int, image_filter: Any) -> Mapping[str, Launch]:
        """Les calculs à vérifier. Leurs données : les pixels, puis les tableaux du filtre."""


class AnyFilterExercise(FilterExercise):
    """Un exercice qui accepte n'importe quel filtre, même non symétrique."""

    filter_name = "flou"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Ajoute le choix du filtre."""
        super().add_arguments(parser)
        parser.add_argument("--filter", choices=("flou", *FILTERS), default=self.filter_name)

    def read_arguments(self, arguments: argparse.Namespace) -> None:
        """Retient aussi le filtre choisi."""
        super().read_arguments(arguments)
        self.filter_name = arguments.filter

    def chosen_filter(self) -> Filter:
        """Le filtre demandé, ou le flou de la taille choisie."""
        return FILTERS.get(self.filter_name) or blur(self.filter_size)

    def other_filters(self) -> Iterator[tuple[str, tuple[int, int], Filter]]:
        """Tous les filtres fournis, puis des filtres au hasard."""
        for name, image_filter in FILTERS.items():
            yield f"filtre {name}", (13, 37), image_filter
        rng = np.random.default_rng(0)
        for size, shape in ((5, (19, 11)), (7, (5, 300))):
            weights = rng.integers(-3, 9, (size, size)).astype(np.int32)
            yield f"filtre quelconque de taille {size}", shape, Filter(weights, 7)
