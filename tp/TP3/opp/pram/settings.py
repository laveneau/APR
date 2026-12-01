"""Les réglages communs des exercices PRAM, et leurs options en ligne de commande."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass

from unipram import LanguageObserver, Model, StepPrinter
from unipram.trace import wait_for_enter

__all__ = ["Settings"]

_MODELS = {model.name: model for model in (Model.EREW, Model.CREW, Model.CRCW)}


@dataclass(frozen=True)
class Settings:
    """La taille et la graine des données, le modèle et l'affichage des pas."""

    size: int
    seed: int = 2026
    #: remplace le modèle de l'exercice
    model: Model | None = None
    #: affiche chaque pas
    trace: bool = False
    #: affiche chaque pas, avec une pause après chacun
    step: bool = False

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser, size: int) -> None:
        """Ajoute les options ; ``size`` est la taille par défaut."""
        parser.add_argument("--size", type=_size, default=size,
                            help="taille des données (défaut : %(default)s)")
        parser.add_argument("--seed", type=int, default=Settings.seed,
                            help="graine aléatoire (défaut : %(default)s)")
        parser.add_argument("--model", choices=_MODELS,
                            help="essaie un autre modèle que celui de l'exercice")
        parser.add_argument("--trace", action="store_true",
                            help="affiche chaque pas : accès des PE et tableaux")
        parser.add_argument("--step", action="store_true",
                            help="comme --trace, avec une pause après chaque pas")

    @staticmethod
    def read(arguments: argparse.Namespace) -> Settings:
        """Les réglages demandés en ligne de commande."""
        return Settings(arguments.size, arguments.seed, _MODELS.get(arguments.model),
                        arguments.trace, arguments.step)

    @property
    def follows(self) -> bool:
        """Faut-il afficher les pas ?"""
        return self.trace or self.step

    def observers(self, say: Callable[[str], None]) -> list[LanguageObserver]:
        """Ce qui affiche les pas pendant l'exécution."""
        if self.step:
            return [StepPrinter(say, wait_for_enter)]
        return [StepPrinter(say)] if self.trace else []


def _size(text: str) -> int:
    """Lit une taille, qui doit être au moins 1."""
    size = int(text)
    if size < 1:
        raise argparse.ArgumentTypeError("il faut au moins une donnée")
    return size
