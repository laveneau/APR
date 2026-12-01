"""Les données du TP : des formules, que chaque processus calcule pour ses blocs."""

from __future__ import annotations

import numpy as np


def left_matrix(rows, columns):
    """Les valeurs de A, pour ces numéros de lignes et de colonnes."""
    return np.sin((rows[:, None] + 1) * (columns + 2) * 0.317 + rows[:, None] * 1.0071)


def right_matrix(rows, columns):
    """Les valeurs de B, pour ces numéros de lignes et de colonnes."""
    return np.cos((rows[:, None] + 3) * (columns + 1) * 0.713 + columns * 1.0093)


def indices(number, length):
    """Les indices du bloc ``number``, parmi des blocs de ``length`` indices."""
    return np.arange(number * length, (number + 1) * length)


def block_at(matrix, row, column, shape):
    """Le bloc ``(row, column)`` d'une matrice, en lecture seule.

    Les mesures utilisent plusieurs fois les données : il ne faut pas les modifier.
    """
    height, width = shape
    block = matrix(indices(row, height), indices(column, width))
    block.flags.writeable = False
    return block
