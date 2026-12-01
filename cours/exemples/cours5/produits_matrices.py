"""Quatre produits de matrices sur un tore (cours 5, section 3).

Les quatre classes ont la même interface, :class:`MatrixProduct` : le tore et les
blocs ``A(i, j)`` et ``B(i, j)`` du processus, qui ne sont pas modifiés, donnent
le bloc ``C(i, j)``.

    mpiexec -n 4 python -m exemples.cours5.produits_matrices --block 500
"""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod

import numpy as np

from exemples.cours5.anneau import Broadcast, SimpleBroadcast, SumReduce
from opp.mpi import MPI, BidirRing, Direction, Torus


def rotate(
    ring: BidirRing, block: np.ndarray, steps: int = 1
) -> np.ndarray:
    """Décale les blocs de ``steps`` crans vers le précédent ; retourne
    le bloc reçu."""
    for _ in range(steps):
        received = np.empty_like(block)
        request = ring.isend(block, direction=Direction.PREVIOUS)
        ring.recv(received, direction=Direction.NEXT)
        request.Wait()
        block = received
    return block


def transpose_blocks(torus: Torus, block: np.ndarray) -> np.ndarray:
    """Échange les blocs ``(i, j)`` et ``(j, i)`` (le contenu des blocs
    ne change pas)."""
    # le rang du processus P(j, i)
    other = torus.column * torus.width + torus.row
    received = np.empty_like(block)
    torus.communicator.communicator.Sendrecv(
        block, other, recvbuf=received, source=other
    )
    return received


class MatrixProduct(ABC):
    """Produit de deux matrices carrées, réparties par blocs sur un
    tore."""

    @abstractmethod
    def __call__(
        self, torus: Torus, a: np.ndarray, b: np.ndarray
    ) -> np.ndarray:
        """Le bloc ``C(i, j)`` du résultat ; ``a`` et ``b`` ne sont pas
        modifiés."""


class SimpleProduct(MatrixProduct):
    """Une diffusion de A par ligne et une de B par colonne à chaque
    étape."""

    def __init__(self, broadcast: Broadcast | None = None) -> None:
        self.broadcast = broadcast or SimpleBroadcast()

    def __call__(
        self, torus: Torus, a: np.ndarray, b: np.ndarray
    ) -> np.ndarray:
        """À l'étape k, diffuse la colonne k de A et la ligne k de B."""
        c = np.zeros_like(a)
        for k in range(torus.width):
            # chez l'émetteur, une copie du bloc ; chez les autres, de
            # quoi recevoir
            a_k = a.copy() if torus.column == k else np.empty_like(a)
            b_k = b.copy() if torus.row == k else np.empty_like(b)
            self.broadcast(torus.row_ring, k, a_k)
            self.broadcast(torus.column_ring, k, b_k)
            c += a_k @ b_k
        return c


class CannonProduct(MatrixProduct):
    """Uniquement des rotations, après un alignement initial."""

    def __call__(
        self, torus: Torus, a: np.ndarray, b: np.ndarray
    ) -> np.ndarray:
        """Décale les blocs, puis les fait tourner à chaque étape."""
        # ligne i : i crans à gauche
        a = rotate(torus.row_ring, a, torus.row)
        # colonne j : j crans en haut
        b = rotate(torus.column_ring, b, torus.column)
        c = a @ b
        for _ in range(torus.width - 1):
            a = rotate(torus.row_ring, a)
            b = rotate(torus.column_ring, b)
            c += a @ b
        return c


class FoxProduct(MatrixProduct):
    """Diffusion d'une diagonale de A sur les lignes, rotation de B vers
    le haut."""

    def __init__(self, broadcast: Broadcast | None = None) -> None:
        self.broadcast = broadcast or SimpleBroadcast()

    def __call__(
        self, torus: Torus, a: np.ndarray, b: np.ndarray
    ) -> np.ndarray:
        """Diffuse une diagonale de A, et fait tourner B."""
        c = np.zeros_like(a)
        for k in range(torus.width):
            diagonal = (torus.row + k) % torus.width
            a_k = (
                a.copy()
                if torus.column == diagonal
                else np.empty_like(a)
            )
            self.broadcast(torus.row_ring, diagonal, a_k)
            c += a_k @ b
            b = rotate(torus.column_ring, b)
        return c


class SnyderProduct(MatrixProduct):
    """Transposition de B, puis une réduction par ligne pour chaque
    diagonale de C."""

    def __init__(self, reduce: SumReduce | None = None) -> None:
        self.reduce = reduce or SumReduce()

    def __call__(
        self, torus: Torus, a: np.ndarray, b: np.ndarray
    ) -> np.ndarray:
        """Transpose B, puis réduit une diagonale par étape."""
        b = transpose_blocks(torus, b)
        c = np.empty_like(a)
        for k in range(torus.width):
            diagonal = (torus.row + k) % torus.width
            total = self.reduce(torus.row_ring, diagonal, a @ b)
            if total is not None:  # je suis sur la k-ième diagonale
                c = total
            b = rotate(torus.column_ring, b)
        return c


PRODUCTS: dict[str, MatrixProduct] = {
    "simple": SimpleProduct(),
    "Cannon": CannonProduct(),
    "Fox": FoxProduct(),
    "Snyder": SnyderProduct(),
}


def main() -> None:
    """Mesure et vérifie les quatre produits."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--block", type=int, default=500, help="largeur d'un bloc"
    )
    options = parser.parse_args()
    torus, size = Torus.build(), options.block
    n = size * torus.width
    # même graine : mêmes matrices partout
    rng = np.random.default_rng(0)
    a, b = rng.random((n, n)), rng.random((n, n))
    mine = np.s_[
        torus.row * size : (torus.row + 1) * size,
        torus.column * size : (torus.column + 1) * size,
    ]
    a_block, b_block = a[mine].copy(), b[mine].copy()  # copies contiguës
    expected = (a @ b)[mine]
    comm = torus.communicator.communicator
    for name, product in PRODUCTS.items():
        comm.Barrier()
        start = MPI.Wtime()
        c_block = product(torus, a_block, b_block)
        comm.Barrier()
        duration = MPI.Wtime() - start
        correct = comm.allreduce(
            bool(np.allclose(c_block, expected)), MPI.LAND
        )
        if comm.Get_rank() == 0:
            print(
                f"{name:<7}: {duration * 1e3:8.2f} ms  (juste : {correct})"
            )


if __name__ == "__main__":
    main()
