"""Partie commune des exercices 2 à 4 : calculer pi avec p threads.

Le calcul des termes est une fonction donnée à l'étudiant : l'exercice peut la
remplacer par une autre, pour vérifier la façon dont les threads sont utilisés.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable
from typing import Protocol

from opp.concurrency import SlowNumber, ThreadRecorder
from opp.exercise import Exercise
from opp.threads import gil_enabled


def partial_sum(rank: int, nb_threads: int, nb_terms: int) -> float:
    """Somme des termes ``rank, rank + p, rank + 2p...`` de la formule de Leibniz."""
    acc = 0.0
    for n in range(rank, nb_terms, nb_threads):
        acc += (4.0 if n % 2 == 0 else -4.0) / (2 * n + 1)
    return acc


#: la part d'un thread : ``partial_sum(rank, nb_threads, nb_terms)``
PartialSum = Callable[[int, int, int], float]


class PiWork(Protocol):
    """Un calcul de pi écrit par l'étudiant."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""

    def __call__(self, nb_threads: int, nb_terms: int, partial_sum: PartialSum, /) -> float:
        """Retourne pi, calculé par ``nb_threads`` threads."""


class PiExercise(Exercise):
    """Vérifie un calcul de pi, et la façon dont les threads le partagent."""

    student: PiWork
    nb_threads = 4
    nb_terms = 1 << 21
    tries = 5

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Ajoute les nombres de threads, de termes et de mesures."""
        parser.add_argument("--threads", type=int, default=self.nb_threads)
        parser.add_argument("--terms", type=int, default=self.nb_terms,
                            help="nombre de termes de la somme")
        parser.add_argument("--tries", type=int, default=self.tries, help="nombre de mesures")

    def read_arguments(self, arguments: argparse.Namespace) -> None:
        """Retient les options ; il faut au moins un thread et un terme."""
        self.nb_threads = max(1, arguments.threads)
        self.nb_terms, self.tries = max(1, arguments.terms), arguments.tries

    def run(self, verbose: bool) -> None:
        """Mesure le calcul, puis affiche le résultat."""
        if verbose:
            self.say(f"\tGIL actif : {gil_enabled()}")
        self.time(self._compute, self.tries, verbose, f"{self.nb_threads} thread(s)")
        if verbose:
            self.say(f"\tpi = {self.result}")

    def _compute(self) -> None:
        """Lance votre calcul une fois, et garde son résultat."""
        self.result = self.student(self.nb_threads, self.nb_terms, partial_sum)

    def check(self) -> bool:
        """Vérifie la valeur de pi, puis le travail des threads."""
        # l'erreur de la formule est de l'ordre de 1/nb_terms
        if not (isinstance(self.result, float)
                and abs(self.result - math.pi) < 2 / self.nb_terms + 1e-9):
            self.say(f"\trésultat faux : {self.result}")
            return False
        return self.check_threads(8)

    def check_threads(self, nb_threads: int) -> bool:
        """Recommence avec un faux calcul, pour observer les threads."""
        recorder = ThreadRecorder(nb_threads)
        ranks: list[int] = []

        def observed(rank: int, p: int, nb_terms: int) -> SlowNumber:
            ranks.append(rank)
            recorder.visit()
            return SlowNumber(1.0)

        total = self.student(nb_threads, nb_threads, observed)
        if sorted(ranks) != list(range(nb_threads)):
            self.say(f"\tchaque thread doit appeler partial_sum une fois ; rangs : {sorted(ranks)}")
        elif recorder.uses_main_thread():
            self.say("\tle thread principal ne doit pas faire de calcul")
        elif not recorder.simultaneous:
            self.say("\tles threads ne calculent pas en même temps (calcul fait dans la"
                     " section critique, ou join appelé trop tôt ?)")
        elif total != nb_threads:
            self.say(f"\tdes additions sont perdues ({total} au lieu de {nb_threads}) :"
                     " il manque une section critique")
        else:
            return True
        return False
