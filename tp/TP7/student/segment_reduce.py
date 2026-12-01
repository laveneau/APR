"""La partie commune des quatre réductions : la méthode __call__ est à compléter
(exercice 1)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from opp.gpu import Pattern
from segments import SEGMENT


class SegmentReduce(Pattern, ABC):
    """Réduit chaque segment de 1024 valeurs, et remplit le segment avec le résultat.

    Chaque segment est traité par **un** bloc, quel que soit le nombre de threads.
    Une sous-classe fournit le noyau, dont les paramètres sont ``source`` et ``result``.
    """

    def __init__(self, functor, threads) -> None:
        if threads not in (32, 64, 128, 256, 512, 1024):
            raise ValueError("le nombre de threads doit être une puissance de 2, "
                             "entre 32 et 1024")
        super().__init__(threads)
        self.functor = functor

    @staticmethod
    @abstractmethod
    def kernel(functor, dtype):
        """Le noyau, pour ce foncteur et ce type de valeurs."""

    def __call__(self, source, result) -> None:
        """Lance le noyau, avec un bloc par segment."""
        # TODO (exercice 1) : lancer self.kernel(self.functor, source.dtype), avec
        # kernel[blocs, threads par bloc, 0, taille de la mémoire partagée en octets](...)
        pass
