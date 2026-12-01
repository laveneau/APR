"""Exercice 1 : lancer des threads, puis attendre leur fin.

    python exo1.py --threads 4
"""

from __future__ import annotations

import argparse
import time

from opp.concurrency import ThreadRecorder
from opp.exercise import Exercise, run_as_script


class Exercise1(Exercise):
    """Vérifie que les threads travaillent ensemble, et qu'ils sont attendus."""

    nb_threads = 4

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Ajoute le nombre de threads."""
        parser.add_argument("--threads", type=int, default=self.nb_threads)

    def read_arguments(self, arguments: argparse.Namespace) -> None:
        """Retient le nombre de threads, au moins 1."""
        self.nb_threads = max(1, arguments.threads)

    def run(self, verbose: bool) -> None:
        """Note les rangs et les threads que votre fonction utilise."""
        self.recorder = ThreadRecorder(self.nb_threads)
        self.ranks: list[int] = []

        def greet(rank: int) -> None:
            self.recorder.visit()
            time.sleep(0.05)
            if verbose:
                self.say(f"\tbonjour du thread {rank}")
            self.ranks.append(rank)

        self.student(self.nb_threads, greet)
        # tout doit être fini ici : on regarde avant que d'autres threads avancent
        self.finished, self.final_ranks = self.recorder.all_finished(), sorted(self.ranks)

    def check(self) -> bool:
        """Affiche la première erreur trouvée."""
        if self.recorder.uses_main_thread():  # lui n'est jamais fini : à tester en premier
            self.say("\tle thread principal ne doit pas appeler greet lui-même")
        elif not self.finished:
            self.say("\tvotre fonction n'attend pas la fin de tous les threads")
        elif self.final_ranks != list(range(self.nb_threads)):
            self.say(f"\trangs attendus : 0 à {self.nb_threads - 1}, obtenus : {self.final_ranks}")
        elif not self.recorder.simultaneous:
            self.say("\tles threads ne sont pas lancés en même temps")
        else:
            return True
        return False


if __name__ == "__main__":
    from student.exo1 import HelloThreads

    run_as_script(Exercise1("1 (premiers threads)", HelloThreads()))
