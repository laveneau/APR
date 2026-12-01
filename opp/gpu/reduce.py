"""Patron REDUCE sur GPU (cours 4) : réduction par bloc en mémoire partagée.

Chaque bloc charge ses valeurs en mémoire partagée (``nil`` pour les threads
au-delà de la fin du tableau), puis les réduit par sauts doublants : au pas
``j``, le thread ``tid`` multiple de ``2j`` combine sa case avec la case
``tid + j``. Le résultat de chaque bloc est rangé dans un tableau de résultats
partiels, que l'on réduit de la même façon, jusqu'à n'avoir qu'une valeur.

Le foncteur doit être associatif ; ``nil`` est son élément neutre.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any

import numpy as np
import unigpu as gpu

from opp.gpu.pattern import (
    DEFAULT_THREADS,
    Pattern,
    as_device,
    device_function,
    nb_blocks,
)

__all__ = ["Reduce"]


class Reduce(Pattern):
    """Réduction d'un tableau avec un foncteur associatif.

    >>> def addition(a, b):
    ...     return a + b
    >>> values = np.arange(1000, dtype=np.int32)
    >>> Reduce(addition)(values, 0)  # doctest: +SKIP
    499500
    """

    def __init__(
        self,
        functor: Callable[[Any, Any], Any],
        threads: int = DEFAULT_THREADS,
    ) -> None:
        if threads & (threads - 1):
            raise ValueError(
                "le nombre de threads par bloc doit être "
                "une puissance de 2"
            )
        super().__init__(threads)
        self.functor = functor

    @staticmethod
    @cache
    def kernel(functor: Callable[[Any, Any], Any], dtype: np.dtype
    ) -> Any:
        """Le noyau : chaque bloc réduit son segment, en arbre."""
        op = device_function(functor)

        @gpu.jit
        def reduce_per_block(data, partials, nil):
            # taille donnée au lancement
            shared = gpu.shared.array(0, dtype)
            tid = gpu.threadIdx.x
            i = gpu.grid(1)
            shared[tid] = data[i] if i < data.size else nil
            gpu.syncthreads()
            jump = 1
            while jump < gpu.blockDim.x:
                if tid % (2 * jump) == 0:
                    shared[tid] = op(shared[tid], shared[tid + jump])
                gpu.syncthreads()
                jump *= 2
            if tid == 0:
                partials[gpu.blockIdx.x] = shared[0]

        return reduce_per_block

    def __call__(self, data: Any, nil: Any, stream: Any = 0) -> Any:
        """Réduit ``data`` (tableau NumPy ou tableau GPU) ; retourne un
        scalaire."""
        data = as_device(data).ravel()
        if data.size == 0:
            return data.dtype.type(nil)
        nil = data.dtype.type(nil)
        kernel = self.kernel(self.functor, data.dtype)
        shared_bytes = self.threads * data.dtype.itemsize
        while data.size > 1:
            blocks = nb_blocks(data.size, self.threads)
            partials = gpu.device_array(blocks, data.dtype)
            kernel[blocks, self.threads, stream, shared_bytes](
                data, partials, nil
            )
            data = partials
        return data.copy_to_host(stream=stream)[0]
