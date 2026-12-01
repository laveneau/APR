"""Exercice 1 : la place de chaque processus dans un tore.

    mpiexec -n 9 python show_grid.py
"""

from __future__ import annotations

from opp.mpi import MPI, Torus


def main() -> None:
    """Affiche la place de chaque processus dans la grille."""
    torus = Torus.build()
    mine = (f"Processus {torus.communicator.rank} :"
            f" ligne {torus.row}, colonne {torus.column},"
            f" rang {torus.row_ring.rank} dans sa ligne,"
            f" rang {torus.column_ring.rank} dans sa colonne,"
            f" sur {MPI.Get_processor_name()}")
    # le processus 0 reçoit toutes les lignes, dans l'ordre (les autres, None)
    for line in torus.communicator.communicator.gather(mine) or ():
        print(line)


if __name__ == "__main__":
    main()
