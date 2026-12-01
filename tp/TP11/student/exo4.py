"""Exercice 4 : diffusion par paquets.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import numpy as np

from opp.exercise import StudentWork
from opp.mpi import Ring


class PipelinedBroadcast(StudentWork):
    """Découpe le message en paquets, transmis à la chaîne."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, ring: Ring, root: int, buffer: np.ndarray,
                 packets: int) -> None:
        """Remplit ``buffer`` avec le message du processus ``root``.

        :param packets: le nombre de paquets.
        """
        # TODO : np.array_split(buffer, packets) donne les paquets, sans copier
        # leurs valeurs : recevoir dans un paquet remplit donc buffer.
        raise NotImplementedError
