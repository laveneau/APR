"""Compare un résultat à celui attendu, pour les exercices de tous les TP."""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["CloseValues", "Comparison", "array_problem"]


class Comparison:
    """Compare un résultat à celui attendu, et décrit la première différence."""

    mistakes = "valeurs fausses"

    def problem(self, result: np.ndarray, expected: np.ndarray) -> str | None:
        """Le message à afficher (``None`` si le résultat est juste)."""
        wrong = np.flatnonzero(self.differs(result, expected))
        if not wrong.size:
            return None
        first = int(wrong[0])
        return (f"{wrong.size} {self.mistakes}. {self.place(first)} :"
                f" {self.show(result.flat[first])} au lieu de {self.show(expected.flat[first])}")

    def differs(self, result: np.ndarray, expected: np.ndarray) -> np.ndarray:
        """Pour chaque case : sa valeur est-elle fausse ?"""
        different: np.ndarray = result != expected
        return different

    def place(self, index: int) -> str:
        """Le nom d'une case dans le message d'erreur."""
        return f"Case {index}"

    def show(self, value: Any) -> str:
        """Une valeur, telle que le message d'erreur l'affiche."""
        return str(value)


class CloseValues(Comparison):
    """Pour des nombres, avec une petite erreur permise.

    :param place: la position d'une valeur, par exemple ``"H[{}]"``.
    """

    def __init__(self, place: str, tolerance: float = 0) -> None:
        self._place, self._tolerance = place, tolerance

    def differs(self, result: np.ndarray, expected: np.ndarray) -> np.ndarray:
        """Pour chaque case : l'erreur dépasse-t-elle celle permise ?"""
        # « not <= » et non « > » : nan est ainsi refusé
        different: np.ndarray = ~(self.distance(result, expected) <= self._tolerance)
        return different

    def distance(self, result: np.ndarray, expected: np.ndarray) -> np.ndarray:
        """L'erreur sur chaque valeur, calculée avec 64 bits."""
        distance: np.ndarray = abs(result.astype(np.float64) - expected)
        return distance

    def place(self, index: int) -> str:
        """La position, écrite avec le modèle donné au constructeur."""
        return self._place.format(index)


def array_problem(result: Any, expected: np.ndarray, comparison: Comparison) -> str | None:
    """Vérifie le type et la taille d'un résultat, puis ses valeurs."""
    if not isinstance(result, np.ndarray):
        return f"votre fonction doit retourner un tableau, et non {result!r}"
    if result.shape != expected.shape:
        return f"tableau de taille {result.shape} au lieu de {expected.shape}"
    return comparison.problem(result, expected)
