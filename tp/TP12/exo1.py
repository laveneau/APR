"""Exercice 1 : chaque processus lit son bloc dans un fichier.

    mpiexec -n 4 python exo1.py
"""

from __future__ import annotations

import tempfile
from functools import partial
from pathlib import Path

import numpy as np

from linear_data import full_rows, vector
from linear_exercise import LinearExercise, block_of, ring_on, vector_problem
from opp.mpi_exercise import MpiCase, run_with_mpi


class Exercise1(LinearExercise):
    """Vérifie la lecture d'un bloc de lignes, dans une matrice ou un vecteur."""

    size = 512
    folder: Path

    def run(self, verbose):
        """Crée les fichiers dans un dossier temporaire, effacé à la fin."""
        # tous les processus utilisent le dossier créé par le processus 0
        with tempfile.TemporaryDirectory() as mine:
            self.folder = Path(self.comm.bcast(mine))
            super().run(verbose)
            self.comm.Barrier()  # plus personne ne lit les fichiers

    def other_cases(self, comm):
        """De petites matrices, puis un vecteur."""
        yield from super().other_cases(comm)
        size = self.rounded(comm, 20)
        yield self.file_case(comm, f"vecteur de taille {size}", size, vector)

    def case(self, comm, name, size):
        """La lecture d'une matrice carrée de cette taille."""
        return self.file_case(comm, name, size, partial(full_rows, columns=size))

    def file_case(self, comm, name, size, values):
        """Écrit le fichier, puis vérifie le bloc lu par chaque processus.

        :param values: donne le contenu des lignes à partir de leurs indices.
        """
        ring = ring_on(comm)
        path = self.folder / f"{values(np.arange(1)).ndim}-{size}.npy"
        if ring.rank == 0:
            np.save(path, values(np.arange(size)))
        ring.barrier()  # le fichier est écrit
        expected = values(block_of(ring, size))
        return MpiCase(name, {"votre programme": lambda: self.student(ring, path)},
                       lambda result: vector_problem(result, expected, "Valeur {} du bloc"))


if __name__ == "__main__":
    from student.exo1 import ReadBlock

    run_with_mpi(Exercise1("1 (lecture)", ReadBlock()))
