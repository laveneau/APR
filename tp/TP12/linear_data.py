"""Les données du TP : des formules, que chaque processus calcule pour ses lignes.

Aucun processus ne crée donc la matrice entière, et les valeurs ne dépendent pas
du nombre de processus.
"""

from __future__ import annotations

import numpy as np


def full_rows(rows: np.ndarray, columns: int) -> np.ndarray:
    """Les lignes de numéros ``rows`` d'une matrice pleine."""
    return np.sin(rows[:, None] * 1.3 + np.arange(columns) * 0.7)


def lower_rows(rows: np.ndarray, size: int) -> np.ndarray:
    """Les lignes de numéros ``rows`` d'une matrice triangulaire inférieure.

    Sa diagonale est grande par rapport au reste : les erreurs d'arrondi restent petites.
    """
    columns = np.arange(size)
    below = full_rows(rows, size) / size * (columns < rows[:, None])
    return below + 2.0 * (columns == rows[:, None])


def vector(indices: np.ndarray) -> np.ndarray:
    """Les valeurs d'indices ``indices`` d'un vecteur."""
    return np.cos(indices * 0.9) + 2
