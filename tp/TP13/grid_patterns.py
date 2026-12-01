"""Les communications sur un anneau ou un tore.

La diffusion et la somme sont fournies : voir le cours 5, section 2.2. Vous écrivez
la rotation et l'échange de blocs. Chaque produit reçoit les communications dont il
a besoin quand on le construit.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from opp.mpi import BidirRing, Ring, Torus

#: ``rotate(ring, block, steps)`` : le bloc reçu après ``steps`` crans
Rotate = Callable[[BidirRing, np.ndarray, int], np.ndarray]
#: ``transpose(torus, block)`` : le bloc du processus symétrique
Transpose = Callable[[Torus, np.ndarray], np.ndarray]
#: ``broadcast(ring, root, buffer)`` remplit ``buffer``, sauf chez ``root``
Broadcast = Callable[[Ring, int, np.ndarray], None]
#: ``reduce(ring, root, values)`` : le total chez ``root``, ``None`` ailleurs
Reduce = Callable[[Ring, int, np.ndarray], np.ndarray | None]


class RingBroadcast:
    """Diffusion : chaque processus obtient le contenu de ``buffer`` chez ``root``."""

    def __call__(self, ring: Ring, root: int, buffer: np.ndarray) -> None:
        """Remplit ``buffer`` avec le tableau du processus ``root``."""
        if ring.rank != root:
            ring.recv(buffer)
        if ring.next != root:
            ring.send(buffer)


class RingSum:
    """Somme des tableaux ``values`` de l'anneau, connue seulement de ``root``."""

    def __call__(self, ring: Ring, root: int, values: np.ndarray) -> np.ndarray | None:
        """La somme pour le processus ``root``, et ``None`` pour les autres."""
        total = values.copy()
        if ring.previous != root:  # root + 1 commence sans recevoir
            partial = np.empty_like(total)
            ring.recv(partial)
            total += partial
        if ring.rank == root:
            return total
        ring.send(total)
        return None
