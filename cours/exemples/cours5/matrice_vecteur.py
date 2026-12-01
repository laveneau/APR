"""Produit matrice-vecteur sur un anneau (cours 5, section 2.3).

Le processus ``q`` possède ``r = n / p`` lignes de la matrice et ``r`` valeurs du
vecteur. Les blocs du vecteur font le tour de l'anneau ; les lignes ne bougent pas.

    mpiexec -n 4 python -m exemples.cours5.matrice_vecteur --size 1000
"""

from __future__ import annotations

import argparse

import numpy as np

from exemples.cours5.anneau import AllGather
from opp.mpi import Ring


class RingMatrixVector:
    """``Y = A X`` ; avec ``r = 1``, chaque processus a une ligne et une
    valeur."""

    def __call__(
        self, ring: Ring, rows: np.ndarray, x_block: np.ndarray
    ) -> np.ndarray:
        """Retourne le bloc de ``y`` de ce processus."""
        r = x_block.size
        if rows.shape != (r, r * ring.size):
            raise ValueError("il faut r lignes de r * p valeurs")
        result = np.zeros(r, np.result_type(rows, x_block))
        sent, received = x_block.copy(), np.empty_like(x_block)
        for step in range(ring.size):
            # pendant le calcul
            requests = [ring.isend(sent), ring.irecv(received)]
            # première colonne de ce bloc
            first = (ring.rank - step) % ring.size * r
            result += rows[:, first : first + r] @ sent
            for request in requests:
                request.Wait()
            sent, received = received, sent
        return result


def main() -> None:
    """Vérifie le résultat, et affiche la durée du calcul."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=1000)
    options = parser.parse_args()
    ring = Ring()
    r = options.size // ring.size
    n = r * ring.size  # p doit diviser n
    rng = np.random.default_rng(0)  # même graine : même matrice partout
    a, x = rng.random((n, n)), rng.random(n)
    mine = slice(ring.rank * r, (ring.rank + 1) * r)
    y = AllGather()(
        ring, RingMatrixVector()(ring, a[mine], x[mine])
    ).reshape(-1)
    if ring.rank == 0:
        print(
            f"n = {n}, p = {ring.size}, juste : {np.allclose(y, a @ x)}"
        )


if __name__ == "__main__":
    main()
