"""Exercices sur GPU décrits par des cas.

Un :class:`Case` contient des données, les calculs à faire dessus et les résultats
attendus. Il ne change jamais : pour vérifier d'autres données, on crée un autre cas.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from itertools import chain

import numpy as np
import unigpu as gpu

from opp.benchmark import Candidate
from opp.chrono import format_duration
from opp.comparison import Comparison
from opp.gpu_exercise import GpuExercise

__all__ = ["Case", "CaseExercise", "Launch", "Output"]

#: lance le travail de l'étudiant : les données, puis les tableaux résultats, sur le GPU
Launch = Callable[[Sequence[gpu.DeviceArray], Sequence[gpu.DeviceArray]], None]


@dataclass(frozen=True)
class Output:
    """Un tableau que chaque calcul doit remplir.

    :param blank: son contenu avant chaque calcul.
    """

    blank: np.ndarray
    comparison: Comparison = field(default_factory=Comparison)


@dataclass(frozen=True)
class Case:
    """Des données, les calculs à faire dessus et les résultats attendus.

    :param outputs: les tableaux résultats.
    :param expected: fait le même calcul avec NumPy (un tableau pour chaque résultat).
    :param launches: les calculs, avec leur nom ; ils ont tous les mêmes résultats.
    """

    name: str
    inputs: Sequence[np.ndarray]
    outputs: Sequence[Output]
    expected: Callable[[], Sequence[np.ndarray]]
    launches: Mapping[str, Launch]

    def on_device(self) -> tuple[list[gpu.DeviceArray], list[gpu.DeviceArray]]:
        """Les données et les tableaux résultats, copiés sur le GPU."""
        return ([gpu.to_device(values) for values in self.inputs],
                [gpu.to_device(output.blank) for output in self.outputs])

    def compute(self, name: str) -> list[np.ndarray]:
        """Les résultats du calcul qui a ce nom."""
        inputs, results = self.on_device()
        self.launches[name](inputs, results)
        return [result.copy_to_host() for result in results]

    def problems(self) -> Iterator[str]:
        """Ce qui ne va pas dans chaque calcul faux."""
        expected = self.expected()
        for name, launch in self.launches.items():
            problem = self._problem(launch, expected)
            if problem is not None:
                yield f"{self.name}, {name} : {problem}"

    def _problem(self, launch: Launch, expected: Sequence[np.ndarray]) -> str | None:
        """Lance un calcul ; retourne ce qui ne va pas, ou ``None``."""
        inputs, results = self.on_device()
        launch(inputs, results)
        if not all(np.array_equal(before, after.copy_to_host())
                   for before, after in zip(self.inputs, inputs, strict=True)):
            return "les données de départ ont été modifiées"
        problems = (output.comparison.problem(result.copy_to_host(), values)
                    for output, result, values
                    in zip(self.outputs, results, expected, strict=True))
        return next((problem for problem in problems if problem is not None), None)


class CaseExercise(GpuExercise):
    """Un exercice qui mesure un cas, puis le vérifie avec d'autres."""

    def prepare(self) -> None:
        """Prépare les données ; ``run`` et le benchmark commencent par là."""
        self.case = self.main_case()

    def run(self, verbose: bool) -> None:
        """Lance les calculs, et affiche leurs durées si ``verbose`` est vrai."""
        self.prepare()
        if not verbose:
            return
        self.say(f"\t{self.describe()}, sur {gpu.get_current_device()}")
        for candidate in self.gpu_candidates():
            first, others = self.time_program(candidate.run)
            self.say(f"\t{candidate.name:<22} : {format_duration(others.best):>9}"
                     f" (premier lancement : {format_duration(first.best)})")

    def candidates(self) -> list[Candidate]:
        """Les programmes à comparer : NumPy, puis ceux de l'étudiant."""
        return [Candidate("NumPy (CPU)", self.case.expected), *self.gpu_candidates()]

    def gpu_candidates(self) -> list[Candidate]:
        """Les calculs du cas mesuré, sur les mêmes tableaux."""
        inputs, results = self.case.on_device()
        return [self.gpu_candidate(name, partial(launch, inputs, results))
                for name, launch in self.case.launches.items()]

    def check(self) -> bool:
        """Vérifie tous les cas, et affiche le premier problème trouvé."""
        cases = chain([self.case], self.other_cases())
        problem = next((problem for case in cases for problem in case.problems()), None)
        if problem is not None:
            self.say(f"\t{problem}")
        return problem is None

    @abstractmethod
    def main_case(self) -> Case:
        """Le cas choisi par les options, aussi utilisé pour les mesures."""

    def other_cases(self) -> Iterable[Case]:
        """D'autres cas à vérifier (aucun par défaut)."""
        return ()
