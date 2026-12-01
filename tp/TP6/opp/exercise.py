"""Squelette commun des exercices de TP.

Chaque exercice est une sous-classe de :class:`Exercise` (patron « méthode
modèle ») : :meth:`Exercise.evaluate` vérifie que le travail de l'étudiant est
implanté, le lance (:meth:`Exercise.run`), puis vérifie le résultat
(:meth:`Exercise.check`). Le travail de l'étudiant est un objet
:class:`StudentWork` injecté dans le constructeur : l'exercice dépend de cette
abstraction, et non du code de l'étudiant (inversion des dépendances).

Un script d'exercice se termine par ``main(MonExercice(...))`` : la ligne de
commande est lue par ``argparse`` (options décrites par
:meth:`Exercise.add_arguments`), et le code de retour vaut 0 si l'exercice
semble fonctionner.
"""

from __future__ import annotations

import argparse
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, Generic, TypeVar

from opp.chrono import Timing, measure

__all__ = ["NOT_WRITTEN", "Exercise", "StudentWork", "configure", "main", "run_as_script"]

#: ce que dit un exercice qui n'est pas écrit (les tests reconnaissent ce texte)
NOT_WRITTEN = "n'est pas encore implanté"


class StudentWork(ABC):
    """Travail de l'étudiant : une classe par exercice, dans ``student/``."""

    @abstractmethod
    def is_implemented(self) -> bool:
        """Retourne ``True`` une fois l'exercice écrit."""


W = TypeVar("W", bound=StudentWork)


class Exercise(ABC, Generic[W]):
    """Un exercice : options, lancement du travail de l'étudiant et vérification."""

    def __init__(self, name: str, student: W, output: Callable[[str], None] = print):
        self.name = name
        self.student = student
        self._output = output

    # ---- ligne de commande -------------------------------------------------

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Ajoute les options propres à l'exercice (aucune par défaut)."""

    def read_arguments(self, arguments: argparse.Namespace) -> None:
        """Lit les options après analyse de la ligne de commande."""

    # ---- patron « méthode modèle » -------------------------------------------

    def evaluate(self, verbose: bool = True) -> bool:
        """Lance et vérifie l'exercice ; retourne ``True`` s'il semble fonctionner."""
        if not self.student.is_implemented():
            self.say(self.unwritten())
            return False
        if verbose:
            self.say(self.announcement())
        self.run(verbose)
        works = self.check()
        self.say(self.verdict(works))
        return works

    def unwritten(self) -> str:
        """Le message affiché si l'exercice n'est pas écrit."""
        return f"L'exercice {self.name} {NOT_WRITTEN}..."

    def announcement(self) -> str:
        """Le message affiché avant de lancer l'exercice."""
        return f"Lancement de l'exercice {self.name}..."

    def verdict(self, works: bool) -> str:
        """Le message affiché à la fin."""
        if works:
            return f"Bravo : l'exercice {self.name} SEMBLE FONCTIONNER !"
        return f"Raté : l'exercice {self.name} NE FONCTIONNE PAS !"

    @abstractmethod
    def run(self, verbose: bool) -> None:
        """Prépare les données et lance le travail de l'étudiant."""

    @abstractmethod
    def check(self) -> bool:
        """Vérifie le résultat calculé par l'étudiant."""

    # ---- outils pour les sous-classes ----------------------------------------

    def say(self, message: str) -> None:
        """Affiche un message, avec la fonction donnée au constructeur."""
        self._output(message)

    def time(self, function: Callable[[], object], tries: int = 5,
             verbose: bool = True, label: str = "Travail de l'étudiant") -> Timing:
        """Mesure ``function`` sur ``tries`` essais et affiche le résultat."""
        timing = measure(function, tries)
        if verbose:
            self.say(f"\t{label} : {timing}")
        return timing


def configure(exercise: Exercise[Any], argv: Sequence[str] | None = None) -> None:
    """Règle l'exercice avec ces options (par défaut, celles de la ligne de commande)."""
    parser = argparse.ArgumentParser(description=f"Exercice {exercise.name}")
    exercise.add_arguments(parser)
    exercise.read_arguments(parser.parse_args(argv))


def main(exercise: Exercise[Any], argv: Sequence[str] | None = None) -> int:
    """Point d'entrée d'un script d'exercice ; retourne le code de sortie."""
    configure(exercise, argv)
    return 0 if exercise.evaluate() else 1


def run_as_script(exercise: Exercise[Any]) -> None:
    """Lance l'exercice et termine le programme avec le bon code de retour."""
    sys.exit(main(exercise))
