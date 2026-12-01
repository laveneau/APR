"""Exercices de TP sur PRAM : l'étudiant écrit un algorithme dans un fichier ``.pram``.

Un exercice PRAM est une sous-classe de :class:`PramExercise`. Elle décrit :

* l'algorithme à écrire (:attr:`PramExercise.signature`) et l'endroit de sa réponse
  (:attr:`PramExercise.answer`) ;
* le modèle à respecter (:attr:`PramExercise.model`) et les écritures concurrentes
  (:attr:`PramExercise.writes`) ;
* les données et les réponses attendues (:meth:`PramExercise.cases`) ;
* éventuellement, des bornes de coût (:meth:`PramExercise.cost_bounds`).

En ligne de commande::

    python exo1.py                       # modèle et coûts vérifiés
    python exo1.py --trace --size 8      # ... avec le détail de chaque pas
    python exo1.py --step --size 8       # ... et une pause après chaque pas
"""

from __future__ import annotations

import argparse
from abc import abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from random import Random
from textwrap import indent
from typing import Any

from opp.exercise import Exercise
from opp.pram.answers import Answer, Returned
from opp.pram.costs import CostBounds, in_french
from opp.pram.settings import Settings
from opp.pram.work import PramWork, UnreadableWorkError
from unipram import (
    AccessViolation,
    Algorithm,
    ArbitraryWrite,
    Costs,
    Model,
    Outcome,
    PramRuntimeError,
    WritePolicy,
    explain,
)

__all__ = ["Attempt", "Case", "PramExercise"]


@dataclass(frozen=True)
class Case:
    """Les valeurs données à l'algorithme, et la réponse attendue."""

    arguments: Sequence[Any]
    expected: Any
    title: str = "les données"


@dataclass(frozen=True)
class Attempt:
    """Un essai : ses coûts (ceux du cas qui a le plus de pas) et ses problèmes."""

    costs: Costs
    problems: tuple[str, ...] = ()

    @property
    def works(self) -> bool:
        """Vrai si l'essai n'a aucun problème."""
        return not self.problems


class PramExercise(Exercise[PramWork]):
    """Un exercice PRAM ; l'algorithme s'exécute sur la machine idéale."""

    #: la dernière procédure du fichier, par exemple ``scan(Y, op)``
    signature: str
    #: l'endroit de la réponse
    answer: Answer = Returned()
    #: le modèle à respecter
    model: Model = Model.EREW
    #: la valeur d'une case écrite par plusieurs PE (modèle CRCW)
    writes: WritePolicy = ArbitraryWrite()
    #: taille des données par défaut
    default_size: int = 32

    def __init__(self, name: str, student: PramWork,
                 output: Callable[[str], None] = print) -> None:
        super().__init__(name, student, output)
        self.settings = Settings(self.default_size)
        self._problems: tuple[str, ...] = ()

    # ---- ligne de commande -------------------------------------------------

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Ajoute les options communes aux exercices sur la PRAM."""
        Settings.add_arguments(parser, self.default_size)

    def read_arguments(self, arguments: argparse.Namespace) -> None:
        """Retient les réglages demandés."""
        self.settings = Settings.read(arguments)

    # ---- ce que décrit chaque exercice ---------------------------------------

    @abstractmethod
    def cases(self, rng: Random, size: int) -> Sequence[Case]:
        """Les cas à essayer, avec ``size`` données."""

    def data_size(self, size: int) -> int:
        """La taille utilisée quand on en demande une (par exemple, arrondie)."""
        return size

    def cost_bounds(self, size: int) -> CostBounds:
        """Bornes de coût pour ``size`` données (par défaut, aucune)."""
        return CostBounds()

    def max_steps(self, size: int) -> int:
        """Au-delà, on arrête l'algorithme : une boucle est sans doute infinie."""
        return 20 * size + 200

    # ---- essai et verdict -----------------------------------------------------

    def attempt(self, settings: Settings) -> Attempt:
        """Essaie chaque cas avec ces réglages, jusqu'au premier problème."""
        size = self.data_size(settings.size)
        bounds = self.cost_bounds(size)
        costs = Costs()
        try:
            algorithm, called = self._algorithms()
            for case in self.cases(Random(settings.seed), size):
                if settings.follows:
                    self.say(f"\n{case.title} :")
                outcome = self._execute(algorithm, [*case.arguments, *called], settings)
                costs = max(costs, outcome.costs, key=lambda c: (c.steps, c.work))
                problem = self.answer.problem(outcome, case.expected)
                problems = [problem] if problem else bounds.problems(outcome.costs)
                if problems:
                    return Attempt(outcome.costs, tuple(problems))
        except UnreadableWorkError as error:
            return Attempt(costs, (str(error),))
        except AccessViolation as violation:
            return Attempt(costs, (f"modèle non respecté : {explain(violation)}",))
        except PramRuntimeError as error:
            return Attempt(costs, (f"erreur : {explain(error)}",))
        return Attempt(costs)

    def _algorithms(self) -> tuple[Algorithm, list[Algorithm]]:
        """L'algorithme à essayer, et ceux qu'il reçoit en derniers paramètres."""
        algorithm = self.student.algorithm()
        main = algorithm.main
        found = f"{main.name}({', '.join(main.parameters)})"
        if found != self.signature:
            raise UnreadableWorkError(
                f"{self.student.name} : la dernière procédure doit être "
                f"{self.signature}, et non {found}")
        return algorithm, [work.algorithm() for work in self.student.calls]

    def _execute(self, algorithm: Algorithm, arguments: Sequence[Any],
                 settings: Settings) -> Outcome:
        """Exécute l'algorithme avec le modèle et les observateurs choisis."""
        return algorithm.run(*arguments, model=settings.model or self.model,
                             writes=self.writes, observers=settings.observers(self.say),
                             max_steps=self.max_steps(self.data_size(settings.size)))

    def unwritten(self) -> str:
        """Le message affiché si des fichiers restent à écrire."""
        return f"Exercice {self.name} : il reste à écrire {', '.join(self.student.missing())}"

    def run(self, verbose: bool) -> None:
        """Exécute l'algorithme, puis affiche ses coûts."""
        if verbose:
            model = self.settings.model or self.model
            self.say(f"\tmodèle {model.name}, taille {self.data_size(self.settings.size)}")
        attempt = self.attempt(self.settings)
        self._problems = attempt.problems
        if verbose and attempt.costs.steps:
            self.say(f"\tcoûts : {in_french(attempt.costs)}")

    def check(self) -> bool:
        """Affiche les problèmes trouvés par ``run``."""
        for problem in self._problems:
            self.say(indent(problem, "\t"))
        return not self._problems
