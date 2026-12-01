"""Exercices MPI décrits par des cas.

Tous les processus construisent le même exercice et lancent le travail de
l'étudiant. Chacun vérifie **son** résultat, et le processus 0 affiche les messages.
L'exercice est réussi si tous les processus ont le bon résultat.

Les vérifications utilisent :class:`opp.mpi.strict.StrictComm`, qui révèle les
interblocages. Les mesures utilisent le communicateur ordinaire, et ne sont faites
que si tout est juste.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from abc import abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import chain
from typing import Any

from opp.chrono import format_duration, measure
from opp.exercise import Exercise, main
from opp.mpi import MPI
from opp.mpi.chrono import MpiChrono
from opp.mpi.strict import StrictComm
from opp.watchdog import Watchdog

__all__ = ["MpiCase", "MpiExercise", "run_with_mpi"]


@dataclass(frozen=True)
class MpiCase:
    """Des calculs à faire par tous les processus.

    :param launches: les calculs, avec leur nom. Chacun retourne le résultat de
        ce processus.
    :param problem: ce qui ne va pas dans ce résultat (``None`` s'il est juste).
    """

    name: str
    launches: Mapping[str, Callable[[], Any]]
    problem: Callable[[Any], str | None]


def _say_nothing(message: str) -> None:
    """N'affiche pas ce message."""


class MpiExercise(Exercise[Any]):
    """Un exercice lancé par tous les processus d'un communicateur."""

    tries = 5
    time_limit = 30.0  # durée maximale d'un calcul, en secondes

    def __init__(self, name: str, student: Any, output: Callable[[str], None] = print,
                 comm: MPI.Intracomm = MPI.COMM_WORLD) -> None:
        super().__init__(name, student, output if comm.Get_rank() == 0 else _say_nothing)
        self.comm = comm

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Ajoute la durée maximale d'un calcul."""
        parser.add_argument("--time-limit", type=float, default=self.time_limit,
                            help="durée maximale d'un calcul, en secondes")

    def read_arguments(self, arguments: argparse.Namespace) -> None:
        """Retient la durée maximale demandée."""
        self.time_limit = arguments.time_limit

    def run(self, verbose: bool) -> None:
        """Vérifie les cas et, si tout est juste, mesure les calculs."""
        self.problem = self._first_problem()
        if verbose and self.problem is None:
            self.say(f"\t{self.describe()}")
            for name, duration in self.measures().items():
                self.say(f"\t{name:<25} : {format_duration(duration):>9}")

    def check(self) -> bool:
        """Affiche le problème trouvé par ``run``, s'il y en a un."""
        if self.problem is not None:
            self.say(f"\t{self.problem}")
        return self.problem is None

    def measures(self) -> dict[str, float]:
        """La meilleure durée de chaque calcul, en secondes, après un essai non mesuré."""
        case = self.main_case(self.comm)
        chrono = MpiChrono(self.comm)
        durations = {}
        for name, launch in case.launches.items():
            guarded = partial(self._launch, f"{case.name}, {name}", launch)
            guarded()
            durations[name] = measure(guarded, self.tries, chrono).best
        return durations

    @abstractmethod
    def describe(self) -> str:
        """La taille des données."""

    @abstractmethod
    def main_case(self, comm: MPI.Intracomm) -> MpiCase:
        """Le cas choisi par les options, aussi utilisé pour les mesures."""

    def other_cases(self, comm: MPI.Intracomm) -> Iterable[MpiCase]:
        """D'autres cas à vérifier (aucun par défaut)."""
        return ()

    def _launch(self, name: str, launch: Callable[[], Any]) -> Any:
        """Lance un calcul, et arrête tous les processus s'il est trop long."""
        with Watchdog(self.time_limit, partial(self._stop, name)):
            return launch()

    def _stop(self, name: str) -> None:
        """Explique que ce calcul est trop long, puis arrête tous les processus."""
        print(f"[processus {self.comm.Get_rank()}] {name} : toujours pas fini après"
              f" {self.time_limit:g} s. Est-ce un interblocage ? Sinon, augmentez"
              " --time-limit.", flush=True)
        self.comm.Abort(1)

    def _first_problem(self) -> str | None:
        """Ce qui ne va pas, le même message pour tous les processus."""
        comm = StrictComm(self.comm)
        for case in chain([self.main_case(comm)], self.other_cases(comm)):
            for name, launch in case.launches.items():
                title = f"{case.name}, {name}"
                mine = case.problem(self._launch(title, launch))
                comm.Barrier()  # plus personne n'envoie de message
                if mine is None and comm.has_unread_message():
                    mine = "un message envoyé à ce processus n'est jamais reçu"
                for rank, problem in enumerate(self.comm.allgather(mine)):
                    if problem is not None:
                        return f"{title}, processus {rank} : {problem}"
        return None


def run_with_mpi(exercise: MpiExercise, argv: Sequence[str] | None = None) -> None:
    """Lance l'exercice, et termine le programme avec le bon code de retour.

    Si un processus rencontre une erreur, il arrête aussi les autres, qui
    attendraient sinon ses messages pour toujours.
    """
    try:
        code = main(exercise, argv)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        exercise.comm.Abort(1)
        raise  # jamais atteint avec un vrai communicateur
    sys.exit(code)
