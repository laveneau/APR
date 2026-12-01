"""MAP unaire : appliquer une fonction à chaque valeur, en temps constant.

Il lance un thread par valeur, avec un garde-fou ``if i < src.size`` car la
taille n'est pas toujours un multiple du nombre de threads par bloc.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any

import unigpu as gpu

from opp.gpu.pattern import (
    Pattern,
    as_device,
    device_function,
    nb_blocks,
)

__all__ = ["UnaryMap"]


class UnaryMap(Pattern):
    """MAP unaire : ``dst[i] = functor(src[i])`` pour tout ``i``.

    >>> def square(x):
    ...     return x * x
    >>> values = np.arange(4, dtype=np.int32)
    >>> UnaryMap(square)(values).copy_to_host()  # doctest: +SKIP
    array([0, 1, 4, 9], dtype=int32)
    """

    def __init__(
        self, functor: Callable[[Any], Any], threads: int = 1024
    ) -> None:
        super().__init__(threads)
        self.functor = functor

    @staticmethod
    @cache
    def kernel(functor: Callable[[Any], Any]) -> Any:
        """Le noyau qui applique ``functor`` : un thread par valeur."""
        op = device_function(functor)

        @gpu.jit
        def unary_map(src, dst):
            i = gpu.grid(1)
            if i < src.size:
                dst[i] = op(src[i])

        return unary_map

    def __call__(
        self,
        src: Any,
        dst: Any = None,
        dtype: Any = None,
        stream: Any = 0,
    ) -> Any:
        """Applique la fonction à ``src``, et retourne ``dst``.

        :param dst: le résultat ; s'il n'est pas donné, il est créé.
        :param dtype: son type (sinon, celui de ``src``).
        """
        src = as_device(src).ravel()
        if dst is None:
            dst = gpu.device_array(src.size, dtype or src.dtype)
        self.kernel(self.functor)[
            nb_blocks(src.size, self.threads), self.threads, stream
        ](src, dst.ravel())
        return dst
