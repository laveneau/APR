"""Série de variantes : plusieurs solutions d'un même problème, comparées.

Chaque variante est un :class:`~opp.pram.exercise.PramExercise`, avec son modèle et ses
bornes de coût. La série (patron composite) les essaie, de la moins bonne à la
meilleure, et affiche leurs coûts dans un tableau.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from textwrap import indent

from opp.exercise import Exercise, StudentWork
from opp.pram.exercise import PramExercise
from opp.pram.settings import Settings

__all__ = ["PramSeries"]


class _Works(StudentWork):
    """Le travail d'une série : commencé dès qu'une variante est écrite."""

    def __init__(self, variants: Sequence[PramExercise]) -> None:
        self.variants = variants

    def is_implemented(self) -> bool:
        """Vrai si au moins une variante est écrite."""
        return any(variant.student.is_implemented() for variant in self.variants)


class PramSeries(Exercise[_Works]):
    """Un exercice en plusieurs variantes ; ``--variant 2`` n'en lance qu'une."""

    def __init__(self, name: str, variants: Sequence[PramExercise],
                 output: Callable[[str], None] = print) -> None:
        super().__init__(name, _Works(variants), output)
        self.variants = tuple(variants)
        self.settings = self.variants[0].settings
        self._selected = list(enumerate(self.variants, start=1))
        self._failed: list[str] = []
        self._missing: list[str] = []

    # ---- ligne de commande -------------------------------------------------

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Ajoute les options de la PRAM et le choix d'une variante."""
        Settings.add_arguments(parser, self.variants[0].default_size)
        parser.add_argument("--variant", type=int, choices=range(1, len(self.variants) + 1),
                            help="ne lance que cette variante")

    def read_arguments(self, arguments: argparse.Namespace) -> None:
        """Retient les réglages, et les variantes à lancer."""
        self.settings = Settings.read(arguments)
        self._selected = [(number, variant)
                          for number, variant in enumerate(self.variants, start=1)
                          if arguments.variant in (None, number)]
        self.student = _Works([variant for _, variant in self._selected])

    # ---- essais et verdict ---------------------------------------------------

    def unwritten(self) -> str:
        """Le message affiché si aucune variante choisie n'est écrite."""
        files = [name for _, variant in self._selected for name in variant.student.missing()]
        return f"Exercice {self.name} : il reste à écrire {', '.join(dict.fromkeys(files))}"

    def announcement(self) -> str:
        """Le message affiché avant le tableau des coûts."""
        return f"Exercice {self.name}, taille {self.settings.size}"

    def run(self, verbose: bool) -> None:
        """Essaie chaque variante, puis affiche les coûts et les problèmes."""
        self._failed, self._missing = [], []
        rows: list[str] = []
        problems: list[str] = []
        for number, variant in self._selected:
            model = self.settings.model or variant.model
            rows.append(f"\t{number}. {variant.name:<28} {model.name:<6}"
                        + self._try(variant, problems))
        self.say(f"\t{'variante':<31} {'modèle':<6}{'pas':>8}{'travail':>10}{'PE':>8}")
        for line in rows + problems:
            self.say(line)

    def check(self) -> bool:
        """Vrai si toutes les variantes choisies sont écrites et justes."""
        return not self._failed and not self._missing

    def verdict(self, works: bool) -> str:
        """Dit quelles variantes sont fausses, ou restent à écrire."""
        if self._failed:
            return f"Raté : à revoir dans l'exercice {self.name} : {', '.join(self._failed)}"
        if self._missing:
            return ("Jusqu'ici, tout va bien ! Il reste à écrire : "
                    f"{', '.join(dict.fromkeys(self._missing))}")
        return super().verdict(works)

    def _try(self, variant: PramExercise, problems: list[str]) -> str:
        """Essaie une variante ; retourne la fin de sa ligne dans le tableau."""
        missing = variant.student.missing()
        if missing:
            self._missing += missing
            return f"{'à écrire':>26}"
        if self.settings.follows:
            self.say(f"\n{variant.name} :")
        attempt = variant.attempt(self.settings)
        costs = attempt.costs
        line = (f"{costs.steps:>8}{costs.work:>10}{costs.processors:>8}" if costs.steps
                else " " * 26)
        if attempt.works:
            return line
        self._failed.append(variant.name)
        problems += [f"\n\t{variant.name} :",
                     *(indent(text, "\t") for text in attempt.problems)]
        return f"{line}  RATÉ"
