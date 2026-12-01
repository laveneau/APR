"""Les coûts d'un algorithme PRAM : leur affichage et leurs bornes.

Chaque affectation et chaque test est un pas : le nombre exact de pas dépend de la façon
d'écrire l'algorithme. Une borne a donc un ordre de grandeur, comme ``O(log n)``, et une
limite assez large pour accepter plusieurs solutions.
"""

from __future__ import annotations

from dataclasses import dataclass

from unipram import Costs

__all__ = ["Bound", "CostBounds", "constant", "in_french", "linear", "log2", "logarithmic"]


def in_french(costs: Costs) -> str:
    """Les coûts en français : les textes de ``unipram`` sont en anglais."""
    return f"{costs.steps} pas, travail {costs.work}, {costs.processors} PE au plus"


def log2(n: int) -> int:
    """``⌈log2 n⌉`` (0 pour n <= 1) : le nombre de sauts d'un algorithme doublant."""
    return (n - 1).bit_length() if n > 1 else 0


@dataclass(frozen=True)
class Bound:
    """Le plus grand coût accepté, et son ordre de grandeur."""

    limit: int
    order: str


def constant(limit: int) -> Bound:
    """Une borne qui ne dépend pas de la taille."""
    return Bound(limit, "O(1)")


def logarithmic(n: int, factor: int = 8) -> Bound:
    """:param factor: le nombre de pas permis pour chaque saut."""
    return Bound(factor * (log2(n) + 1), "O(log n)")


def linear(n: int, factor: int = 4) -> Bound:
    """:param factor: le travail permis pour chaque donnée."""
    return Bound(factor * (n + 4), "O(n)")


@dataclass(frozen=True)
class CostBounds:
    """Les coûts permis (``None`` : pas de borne)."""

    steps: Bound | None = None
    work: Bound | None = None
    processors: Bound | None = None

    def problems(self, costs: Costs) -> list[str]:
        """Les dépassements, en toutes lettres (aucun si les coûts sont respectés)."""
        return [f"trop de {label} : {measured}. On attend {bound.order}, "
                f"donc {bound.limit} au plus ici"
                for label, measured, bound in (("pas", costs.steps, self.steps),
                                               ("travail", costs.work, self.work),
                                               ("PE", costs.processors, self.processors))
                if bound is not None and measured > bound.limit]
