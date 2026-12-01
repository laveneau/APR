"""Exercice 1 : chaque processus lit son bloc dans un fichier.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from opp.exercise import StudentWork
from opp.mpi import Ring


class ReadBlock(StudentWork):
    """Lit une partie des lignes d'un fichier ``.npy``."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, ring: Ring, path: Path) -> np.ndarray:
        """Le bloc de lignes de ce processus, dans un nouveau tableau."""
        # TODO : np.load(path, mmap_mode="r") ouvre le fichier sans tout lire.
        # Retournez une copie de votre bloc, avec np.array.
        raise NotImplementedError
