"""Partie commune des exercices sur GPU : choix du GPU, mesures et benchmark."""

from __future__ import annotations

import argparse
from abc import abstractmethod
from collections.abc import Callable, Sequence
from typing import Any

import unigpu as gpu

from opp.benchmark import Candidate
from opp.chrono import Timing, measure, warm_up
from opp.exercise import Exercise
from opp.gpu import GpuChrono

__all__ = ["GpuExercise"]


class GpuExercise(Exercise[Any]):
    """Un exercice que l'on peut mesurer, et comparer au même calcul avec NumPy."""

    tries = 10
    budget = 0.5  # durée maximale des mesures, en secondes
    warmup = 1.0  # durée de la chauffe avant chaque mesure, en secondes

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Ajoute le choix du GPU et la durée de sa chauffe."""
        parser.add_argument("--device", help="sim, metal, cuda, opencl...")
        parser.add_argument("--warmup", type=float, default=self.warmup,
                            help="durée de la chauffe du GPU avant chaque mesure, en secondes")

    def read_arguments(self, arguments: argparse.Namespace) -> None:
        """Règle la chauffe et choisit le GPU."""
        self.warmup = arguments.warmup
        if arguments.device:
            gpu.select_device(arguments.device)

    def time_program(self, program: Callable[[], object]) -> tuple[Timing, Timing]:
        """La durée du premier essai sur le GPU, qui comprend la compilation, et
        celles des essais faits après la chauffe."""
        chrono = GpuChrono()
        first = measure(program, 1, chrono)
        warm_up(program, self.warmup, chrono)
        return first, measure(program, self.tries, chrono, self.budget)

    def gpu_candidate(self, name: str, program: Callable[[], object]) -> Candidate:
        """Un programme GPU à comparer aux autres, mesuré après la chauffe."""
        return Candidate(name, program, GpuChrono(), self.warmup)

    @abstractmethod
    def prepare(self) -> None:
        """Prépare les données."""

    @abstractmethod
    def describe(self) -> str:
        """La taille des données, une fois préparées."""

    @abstractmethod
    def candidates(self) -> Sequence[Candidate]:
        """Pour un benchmark : le calcul avec NumPy, puis le travail de l'étudiant."""
