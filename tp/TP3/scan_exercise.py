"""Les données et les résultats attendus des trois exercices sur les scans.

Deux cas sont essayés :

* des lettres, que l'opération colle. Elle est associative mais **pas** commutative :
  ``ab`` n'est pas ``ba``. Le résultat de chaque case montre aussi quelles valeurs elle
  a combinées ;
* des entiers et leur maximum : un scan qui écrit ``+`` au lieu de ``op`` échoue.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import accumulate
from operator import add
from random import Random
from string import ascii_lowercase
from typing import Any

from opp.pram.answers import InPlace
from opp.pram.exercise import Case, PramExercise


@dataclass(frozen=True)
class Monoid:
    """Une opération associative et son élément neutre."""

    op: Callable[[Any, Any], Any]
    neutral: Any


JOIN = Monoid(add, "")
MAXIMUM = Monoid(max, 0)  # pour des entiers positifs


def letters(rng: Random, size: int) -> list[str]:
    """Les lettres de l'alphabet dans l'ordre, puis des lettres au hasard."""
    return [*ascii_lowercase[:size], *rng.choices(ascii_lowercase, k=max(0, size - 26))]


class ScanExercise(PramExercise):
    """Vérifie un scan ; chaque exercice ajoute son modèle et ses coûts."""

    signature = "scan(Y, op)"
    answer = InPlace("Y")
    default_size = 128

    def cases(self, rng: Random, size: int) -> Sequence[Case]:
        """Des lettres à coller, puis des entiers et leur maximum."""
        numbers = [rng.randrange(100) for _ in range(size)]
        return [self._case("des lettres à coller", letters(rng, size), JOIN),
                self._case("le maximum d'entiers", numbers, MAXIMUM)]

    def parameters(self, monoid: Monoid) -> Sequence[object]:
        """Ce que reçoit l'algorithme après le tableau."""
        return [monoid.op]

    def _case(self, title: str, values: list[Any], monoid: Monoid) -> Case:
        """Un cas, avec le résultat calculé par ``itertools.accumulate``."""
        return Case([values, *self.parameters(monoid)],
                    list(accumulate(values, monoid.op)), title)
