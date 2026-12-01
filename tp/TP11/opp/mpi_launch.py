"""Lance un programme Python sur plusieurs processus, avec ``mpiexec``.

Ce module n'importe pas ``mpi4py`` : seul le programme lancé démarre MPI.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

__all__ = ["MpiexecNotFound", "find_mpiexec", "launch"]


class MpiexecNotFound(Exception):
    """La commande ``mpiexec`` est introuvable."""


def find_mpiexec() -> str:
    """Le ``mpiexec`` de l'environnement Python, sinon celui du ``PATH``.

    Il doit être de la même version de MPI que ``mpi4py``.
    """
    folders = [Path(sys.executable).parent, Path(sys.prefix, "Library", "bin")]
    environment = os.pathsep.join(map(str, folders))
    found = shutil.which("mpiexec", path=environment) or shutil.which("mpiexec")
    if found is None:
        raise MpiexecNotFound("mpiexec est introuvable : avez-vous installé les paquets"
                              " de requirements.txt, dans l'environnement activé ?")
    return found


def launch(processes: int, *arguments: str,
           environment: Mapping[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    """Lance ``python arguments`` sur ce nombre de processus, et garde leurs messages.

    :param environment: des variables d'environnement à ajouter.
    """
    # le programme et pytest doivent écrire les accents de la même façon
    variables = {**os.environ, "PYTHONUTF8": "1", **(environment or {})}
    command = [find_mpiexec(), "-n", str(processes), sys.executable, *arguments]
    return subprocess.run(command, env=variables, capture_output=True, encoding="utf-8")
