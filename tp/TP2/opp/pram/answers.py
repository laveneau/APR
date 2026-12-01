"""Où un algorithme PRAM met sa réponse, et en quoi elle est fausse."""

from __future__ import annotations

from abc import ABC, abstractmethod
from reprlib import Repr
from typing import Any

from unipram import Outcome

__all__ = ["Answer", "InPlace", "Returned"]

_REPR = Repr(maxlist=8, maxstring=30, maxlong=30, maxother=40)


def _shown(value: Any) -> str:
    """La valeur en entier, sauf si elle est très longue ; ``?`` est une case vide."""
    text = _REPR.repr(value)
    return "? (case vide)" if text == "?" else text


class Answer(ABC):
    """Lit la réponse d'un algorithme ; ``name`` la désigne dans les messages."""

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def read(self, outcome: Outcome) -> Any:
        """La réponse."""

    @abstractmethod
    def misplaced(self, outcome: Outcome) -> str | None:
        """Le message si la réponse n'est pas au bon endroit."""

    def problem(self, outcome: Outcome, expected: Any) -> str | None:
        """Ce qui ne va pas dans la réponse (``None`` si elle est juste)."""
        answer = self.read(outcome)
        if answer == expected:
            return None
        return self.misplaced(outcome) or "résultat faux : " + self._difference(answer, expected)

    def _difference(self, answer: Any, expected: Any) -> str:
        """Décrit la différence entre la réponse et celle attendue."""
        if not isinstance(expected, list):
            return f"{self.name} vaut {_shown(answer)} au lieu de {_shown(expected)}"
        if not isinstance(answer, list):
            return (f"{self.name} vaut {_shown(answer)} au lieu d'un tableau de "
                    f"{len(expected)} cases")
        if len(answer) != len(expected):
            return f"{self.name} a {len(answer)} cases au lieu de {len(expected)}"
        wrong = [i for i, value in enumerate(expected) if answer[i] != value]
        first = wrong[0]
        return (f"{self.name}[{first}] vaut {_shown(answer[first])} au lieu de "
                f"{_shown(expected[first])}. Cases fausses : {len(wrong)} sur "
                f"{len(expected)}")


class Returned(Answer):
    """La valeur ou le tableau que l'algorithme retourne."""

    def __init__(self) -> None:
        super().__init__("résultat")

    def read(self, outcome: Outcome) -> Any:
        """La valeur retournée par l'algorithme."""
        return outcome.result

    def misplaced(self, outcome: Outcome) -> str | None:
        """Signale un algorithme qui ne retourne rien."""
        if outcome.result is not None:
            return None
        return "l'algorithme ne retourne rien, ou retourne None"


class InPlace(Answer):
    """Un tableau reçu en paramètre, que l'algorithme modifie."""

    def read(self, outcome: Outcome) -> Any:
        """Le contenu du tableau, après l'algorithme."""
        return outcome.arrays[self.name]

    def misplaced(self, outcome: Outcome) -> str | None:
        """Signale un algorithme qui retourne une valeur en plus."""
        if outcome.result is None:
            return None
        return (f"la réponse doit être dans {self.name}, modifié sur place. "
                "L'algorithme ne doit rien retourner")
