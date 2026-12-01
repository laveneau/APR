"""Exercice 5 : nombres premiers jumeaux, avec deux moniteurs.

    python exo5.py --start 1 --end 20000 --threads 8
"""

from __future__ import annotations

import argparse

import numpy as np

from opp.exercise import Exercise, run_as_script
from opp.threads import gil_enabled


def twin_primes(start: int, end: int) -> list[tuple[int, int]]:
    """Référence : les couples (n, n + 2) avec n entre start et end inclus (crible)."""
    sieve = np.ones(end + 3, dtype=bool)
    sieve[:2] = False
    for d in range(2, int((end + 2) ** 0.5) + 1):
        if sieve[d]:
            sieve[d * d::d] = False
    n = np.arange(start, end + 1)
    return [(int(p), int(p) + 2) for p in n[sieve[n] & sieve[n + 2]]]


class Exercise5(Exercise):
    """Compare les couples trouvés à ceux d'un calcul séquentiel."""

    nb_threads = 4
    start, end = 1, 20_000
    tries = 3

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Ajoute le nombre de threads et l'intervalle."""
        parser.add_argument("--threads", type=int, default=self.nb_threads)
        parser.add_argument("-s", "--start", type=int, default=self.start)
        parser.add_argument("-e", "--end", type=int, default=self.end)

    def read_arguments(self, arguments: argparse.Namespace) -> None:
        """Retient les options, si l'intervalle est correct."""
        self.nb_threads = max(1, arguments.threads)
        self.start, self.end = arguments.start, arguments.end
        if not 1 <= self.start <= self.end:
            raise SystemExit("il faut 1 <= start <= end")

    def run(self, verbose: bool) -> None:
        """Mesure la recherche, puis affiche les premiers couples."""
        if verbose:
            self.say(f"\tGIL actif : {gil_enabled()}")
        self.time(self._compute, self.tries, verbose, f"{self.nb_threads} thread(s)")
        if verbose:
            self.say(f"\t{len(self.result)} couples, dont {self.result[:3]}")

    def _compute(self) -> None:
        """Lance votre recherche une fois, et garde son résultat."""
        self.result = self.student(self.start, self.end, self.nb_threads)

    def check(self) -> bool:
        """Dit quels couples manquent, ou sont en trop."""
        expected = twin_primes(self.start, self.end)
        if self.result == expected:
            return True
        if sorted(self.result) == expected:
            self.say("\tles couples sont justes, mais ils ne sont pas triés")
        else:
            missing = sorted(set(expected) - set(self.result))[:5]
            wrong = sorted(set(self.result) - set(expected))[:5]
            self.say(f"\tcouples manquants : {missing} ; couples en trop : {wrong}")
        return False


if __name__ == "__main__":
    from student.exo5 import TwinPrimes

    run_as_script(Exercise5("5 (nombres premiers jumeaux)", TwinPrimes()))
