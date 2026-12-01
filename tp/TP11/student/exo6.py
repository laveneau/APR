"""Exercice 6 : une somme presque sans erreur d'arrondi.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import numpy as np

from opp.exercise import StudentWork
from opp.mpi import Ring


def add(total: float, correction: float, value: float) -> tuple[float, float]:
    """Ajoute ``value`` à ``total`` ; l'erreur d'arrondi est ajoutée à ``correction``."""
    # TODO : les formules de Neumaier (voir le sujet)
    return total, correction


class CompensatedSum(StudentWork):
    """Une somme compensée : le total et sa correction passent de voisin en voisin."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, ring: Ring, values: np.ndarray) -> float | None:
        """La somme pour le dernier processus, et ``None`` pour les autres.

        :param values: les nombres de ce processus ; il peut n'y en avoir aucun.
        """
        # TODO : values contient les nombres de ce processus (il peut n'y en avoir aucun).
        # Le dernier processus retourne la somme, et les autres retournent None.
        return None
