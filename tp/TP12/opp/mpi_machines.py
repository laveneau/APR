"""Vérifie que plusieurs machines peuvent lancer ensemble un programme MPI.

    python -m opp.mpi_machines machines.txt

Lancez ce programme sur la machine qui lancera ``mpiexec``, depuis le dossier du TP
et dans l'environnement activé. Il ne change rien sur les machines. Il vérifie les
connexions entre cette machine et chacune des autres, dans les deux sens, alors que
MPI en ouvre aussi entre les autres.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from socket import create_connection, create_server, gethostname, socket

__all__ = ["CHECKS", "Check", "Connection", "Network", "NetworkBack", "SameEnvironment",
           "SameFolder", "Ssh", "main", "read_machines", "run_command"]

Result = subprocess.CompletedProcess[str]
Run = Callable[[Sequence[str]], Result]

#: affiche le système, le processeur et les versions
DESCRIBE = """
import platform
from importlib.metadata import distributions
names = ("mpi4py", "mpich", "numpy")
found = {f"{d.name} {d.version}" for d in distributions() if d.name in names}
print(platform.system(), platform.machine(), "Python", platform.python_version(),
      *sorted(found))
"""
#: se connecte à une machine (nom, port)
CONNECT = """
import socket, sys
try:
    socket.create_connection((sys.argv[1], int(sys.argv[2])), 5).close()
except OSError as error:
    sys.exit(str(error))
"""
#: envoie à une machine (nom, port) le numéro d'un port, et y attend une connexion
LISTEN = """
import socket, sys
try:
    with socket.create_server(("", 0)) as server:
        server.settimeout(float(sys.argv[3]))
        with socket.create_connection((sys.argv[1], int(sys.argv[2])), 5) as link:
            link.sendall(str(server.getsockname()[1]).encode())
        server.accept()[0].close()
except OSError as error:
    sys.exit(str(error))
"""


def run_command(command: Sequence[str], timeout: float = 30) -> Result:
    """Lance une commande. Une commande absente ou trop longue est un échec."""
    try:
        return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
    except FileNotFoundError:
        return Result(command, 127, "", f"la commande {command[0]} est introuvable")
    except subprocess.TimeoutExpired:
        return Result(command, 124, "", f"la commande n'a pas répondu en {timeout:g} s")


def read_machines(text: str) -> list[str]:
    """Les noms des machines, sans répétition ni nombre de processus."""
    lines = (line.partition("#")[0].split() for line in text.splitlines())
    return list(dict.fromkeys(words[0].partition(":")[0] for words in lines if words))


class Ssh:
    """Lance des commandes sur une machine, sans jamais poser de question."""

    def __init__(self, machine: str, run: Run = run_command) -> None:
        self.machine = machine
        self._run = run

    def __call__(self, *command: str) -> Result:
        """Lance la commande sur la machine, sans jamais demander de mot de passe."""
        return self._run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                          "--", self.machine, shlex.join(command)])


class Check(ABC):
    """Une condition nécessaire pour utiliser une machine."""

    @abstractmethod
    def problem(self, ssh: Ssh) -> str | None:
        """Ce qui ne va pas (``None`` si tout va bien)."""

    def failure(self, result: Result, advice: str) -> str | None:
        """Le conseil, suivi du message d'erreur, si la commande a échoué."""
        return f"{advice}\n{result.stderr}".strip() if result.returncode else None


class Connection(Check):
    """SSH marche sans mot de passe, et la machine est déjà connue."""

    def problem(self, ssh: Ssh) -> str | None:
        """Se connecte et lance une commande qui ne fait rien."""
        return self.failure(ssh("true"), "SSH ne se connecte pas sans poser de question")


class SameFolder(Check):
    """Le dossier du TP a le même chemin."""

    def problem(self, ssh: Ssh) -> str | None:
        """Cherche le dossier courant sur l'autre machine."""
        folder = os.getcwd()
        return self.failure(ssh("test", "-d", folder), f"le dossier {folder} n'y existe pas")


class SameEnvironment(Check):
    """Python a le même chemin, et les versions sont les mêmes."""

    def problem(self, ssh: Ssh) -> str | None:
        """Compare les versions de Python et des paquets des deux machines."""
        command = (sys.executable, "-c", DESCRIBE)
        result = ssh(*command)
        here, there = run_command(command).stdout.strip(), result.stdout.strip()
        if result.returncode or here == there:
            return self.failure(result, f"{sys.executable} n'y marche pas")
        return f"les versions sont différentes\nici : {here}\nlà-bas : {there}"


class Network(Check):
    """La machine peut se connecter à celle-ci, sur un port quelconque."""

    def problem(self, ssh: Ssh) -> str | None:
        """L'autre machine se connecte à un port ouvert ici."""
        with create_server(("", 0)) as server:
            name, port = gethostname(), server.getsockname()[1]
            result = ssh(sys.executable, "-c", CONNECT, name, str(port))
        return self.failure(result, f"elle ne peut pas se connecter à {name}, port {port}"
                                    " (nom inconnu ou pare-feu ?)")


def connect_back(server: socket) -> None:
    """Attend une machine, lit le numéro de port qu'elle envoie, et s'y connecte."""
    link, address = server.accept()
    with link:
        link.settimeout(server.gettimeout())
        port = int(link.recv(16))
    create_connection((address[0], port), 5).close()


class NetworkBack(Check):
    """Cette machine peut se connecter à l'autre, sur un port quelconque."""

    def __init__(self, timeout: float = 10) -> None:
        self._timeout = timeout

    def problem(self, ssh: Ssh) -> str | None:
        """Cette machine se connecte à un port ouvert là-bas."""
        with create_server(("", 0)) as server, ThreadPoolExecutor(1) as pool:
            server.settimeout(self._timeout)
            # si connect_back échoue, l'autre machine attend en vain et le signale
            pool.submit(connect_back, server)
            result = ssh(sys.executable, "-c", LISTEN, gethostname(),
                         str(server.getsockname()[1]), str(self._timeout))
        return self.failure(result, "cette machine ne peut pas s'y connecter (pare-feu ?)")


#: les vérifications, dans l'ordre : chacune utilise les précédentes
CHECKS: tuple[Check, ...] = (Connection(), SameFolder(), SameEnvironment(), Network(),
                             NetworkBack())


def first_problem(ssh: Ssh) -> str | None:
    """Le premier problème trouvé sur cette machine, ou ``None``."""
    problems = (check.problem(ssh) for check in CHECKS)
    return next((problem for problem in problems if problem is not None), None)


def main(argv: Sequence[str] | None = None, run: Run = run_command) -> int:
    """Vérifie chaque machine du fichier ; retourne 0 si elles sont toutes prêtes."""
    parser = argparse.ArgumentParser(description="Vérifie des machines pour MPI.")
    parser.add_argument("file", type=Path, help="le fichier des machines")
    machines = read_machines(parser.parse_args(argv).file.read_text(encoding="utf-8"))
    if not machines:
        print("Le fichier ne contient aucune machine.")
        return 1
    code = 0
    for machine in machines:
        if machine.partition(".")[0] == gethostname().partition(".")[0]:
            print(f"{machine} : cette machine")
            continue
        problem = first_problem(Ssh(machine, run))
        print(f"{machine} : {problem or 'prête'}")
        code = code or int(problem is not None)
    return code


if __name__ == "__main__":
    sys.exit(main())
