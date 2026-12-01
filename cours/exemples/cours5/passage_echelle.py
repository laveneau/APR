"""Passage à l'échelle de MPI (cours 5, section 3).

Trois calculs : π, le produit matrice-vecteur et le produit de matrices.

Chaque processus ne construit que ses propres données, et le chronomètre ne
compte ni le lancement ni la distribution des données. Sur macOS, fixez
``VECLIB_MAXIMUM_THREADS=1`` (``OPENBLAS_NUM_THREADS=1`` ou ``MKL_NUM_THREADS=1``
ailleurs) : sinon chaque processus lance aussi les threads de BLAS. Mesurez
aussi un seul processus **sans** cette variable : c'est la référence à battre.

    mpiexec -n 1 python -m exemples.cours5.passage_echelle produit --sizes 2052 8184
    VECLIB_MAXIMUM_THREADS=1 mpiexec -n 4 \\
        python -m exemples.cours5.passage_echelle produit --sizes 2052 8184
"""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Generic, TypeVar

import numpy as np

from exemples.cours5.matrice_vecteur import RingMatrixVector
from exemples.cours5.produits_matrices import CannonProduct
from opp.mpi import MPI, Communicator, Ring, Torus


R = TypeVar("R")


class Workload(ABC, Generic[R]):
    """Un calcul réparti entre les processus de ``comm`` ; ``R`` : le type du résultat."""

    def __init__(self, comm: MPI.Comm, size: int) -> None:
        self.comm = comm
        self.size = size

    @abstractmethod
    def run(self) -> R:
        """Le calcul à chronométrer."""

    @abstractmethod
    def is_correct(self, result: R) -> bool:
        """Vérifie la part du résultat de ce processus (appelée par tous)."""


class PiWorkload(Workload[float]):
    """π avec ``size`` rectangles, par tranches qui tiennent dans le cache."""

    CHUNK = 1 << 16

    def run(self) -> float:
        """Additionne les rectangles de ce processus, puis réduit."""
        rank, p = self.comm.Get_rank(), self.comm.Get_size()
        start, end, total = rank * self.size // p, (rank + 1) * self.size // p, 0.0
        for first in range(start, end, self.CHUNK):
            x = (np.arange(first, min(first + self.CHUNK, end)) + 0.5) / self.size
            total += float(np.sum(4.0 / (1.0 + x * x)))
        return self.comm.allreduce(total) / self.size

    def is_correct(self, result: float) -> bool:
        """Compare le résultat à pi."""
        return abs(result - np.pi) < 1e-9


class MatrixVectorWorkload(Workload[np.ndarray]):
    """Produit matrice-vecteur sur un anneau ; ``size`` est arrondi à un multiple de p."""

    def __init__(self, comm: MPI.Comm, size: int) -> None:
        self.ring = Ring(Communicator(comm))
        r = size // self.ring.size
        super().__init__(comm, r * self.ring.size)
        self.rows = np.random.default_rng([self.ring.rank, 1]).random((r, self.size))
        self.x = np.random.default_rng(0).random(self.size)
        self.x_block = self.x[self.ring.rank * r:(self.ring.rank + 1) * r].copy()

    def run(self) -> np.ndarray:
        """Multiplie avec l'anneau s'il y a plusieurs processus."""
        if self.ring.size == 1:
            return self.rows @ self.x
        return RingMatrixVector()(self.ring, self.rows, self.x_block)

    def is_correct(self, result: np.ndarray) -> bool:
        """Compare au produit fait par NumPy."""
        return np.allclose(result, self.rows @ self.x)


class ProductWorkload(Workload[np.ndarray]):
    """Produit de Cannon ; ``size`` est arrondi à un multiple de la largeur du tore."""

    def __init__(self, comm: MPI.Comm, size: int) -> None:
        self.torus = Torus.build(comm)
        self.block = size // self.torus.width
        super().__init__(comm, self.block * self.torus.width)
        rng = np.random.default_rng([comm.Get_rank(), 1])
        self.a, self.b = rng.random((self.block, self.block)), rng.random((self.block, self.block))

    def run(self) -> np.ndarray:
        """Multiplie avec Cannon s'il y a plusieurs processus."""
        if self.torus.width == 1:
            return self.a @ self.b
        return CannonProduct()(self.torus, self.a, self.b)

    def _times(self, block: np.ndarray, x: np.ndarray) -> np.ndarray:
        """``M x`` complet, où ``block`` est le bloc de M de ce processus."""
        row, column, width = self.torus.row, self.torus.column, self.block
        result = np.zeros(self.size)
        result[row * width:(row + 1) * width] = block @ x[column * width:(column + 1) * width]
        self.comm.Allreduce(MPI.IN_PLACE, result)
        return result

    def is_correct(self, result: np.ndarray) -> bool:
        """Vérifie le produit avec un vecteur au hasard."""
        # test de Freivalds : C x = A (B x), sans refaire tout le produit
        x = np.random.default_rng(0).random(self.size)
        return np.allclose(self._times(result, x), self._times(self.a, self._times(self.b, x)))


WORKLOADS: dict[str, Callable[[MPI.Comm, int], Workload[Any]]] = {
    "pi": PiWorkload, "matrice-vecteur": MatrixVectorWorkload, "produit": ProductWorkload,
}


def measure(workload: Workload[R], repeat: int) -> tuple[float, bool]:
    """La meilleure durée en ms (après un essai à blanc), et si le résultat est juste partout."""
    comm, result, best = workload.comm, workload.run(), float("inf")
    for _ in range(repeat):
        comm.Barrier()
        start = MPI.Wtime()
        result = workload.run()
        comm.Barrier()  # la durée est celle du processus le plus lent
        best = min(best, MPI.Wtime() - start)
    return best * 1e3, comm.allreduce(bool(workload.is_correct(result)), MPI.LAND)


def main() -> None:
    """Mesure un calcul pour plusieurs tailles de données."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("workload", choices=WORKLOADS)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1020, 2052, 4092],
                        help="nombre de rectangles (pi) ou largeur de la matrice")
    parser.add_argument("--repeat", type=int, default=5)
    options = parser.parse_args()
    comm = MPI.COMM_WORLD
    for size in options.sizes:
        workload = WORKLOADS[options.workload](comm, size)
        duration, correct = measure(workload, options.repeat)
        if comm.Get_rank() == 0:
            print(f"{options.workload}, p = {comm.Get_size():2}, taille {workload.size:>10} :"
                  f" {duration:10.2f} ms  (juste : {correct})", flush=True)


if __name__ == "__main__":
    main()
