"""Exercice 7 (bonus) : où sont les processus, et quel est le débit du réseau ?

    mpiexec -f machines.txt -n 2 python network_speed.py

Deux processus s'envoient un message, plusieurs fois : le processus 0 et le dernier.
"""

from __future__ import annotations

import argparse

import numpy as np

from opp.chrono import format_duration
from opp.mpi import MPI


class PingPong:
    """Un message fait l'aller-retour entre le premier et le dernier processus."""

    def __init__(self, comm, tries):
        self.comm = comm
        self.rank = comm.Get_rank()
        self.last = comm.Get_size() - 1
        self.tries = tries

    def __call__(self, size):
        """La durée d'un aller, en secondes, pour un message de ``size`` octets.

        C'est la moitié du meilleur aller-retour, après un premier essai non mesuré.
        """
        message = np.zeros(size, np.uint8)
        durations = [self.round_trip(message) for _ in range(self.tries + 1)]
        return min(durations[1:]) / 2

    def round_trip(self, message):
        """La durée d'un aller-retour ; les autres processus ne font rien."""
        start = MPI.Wtime()
        if self.rank == 0:
            self.comm.Send(message, self.last)
            self.comm.Recv(message, self.last)
        elif self.rank == self.last:
            self.comm.Recv(message, 0)
            self.comm.Send(message, 0)
        return MPI.Wtime() - start


def main() -> None:
    """Affiche la machine de chaque processus, puis les mesures."""
    parser = argparse.ArgumentParser(description="Mesure le réseau.")
    parser.add_argument("--sizes", type=int, nargs="+", metavar="OCTETS",
                        default=[1, 1_000, 100_000, 1_000_000, 10_000_000, 100_000_000],
                        help="les tailles des messages, en octets")
    parser.add_argument("--tries", type=int, default=10, help="nombre d'essais")
    options = parser.parse_args()

    comm = MPI.COMM_WORLD
    ping_pong = PingPong(comm, options.tries)
    places = comm.gather(f"Processus {ping_pong.rank} : {MPI.Get_processor_name()}")
    durations = [ping_pong(size) for size in options.sizes] if ping_pong.last else []
    if places is None:
        return  # seul le processus 0 affiche les résultats
    print(*places, sep="\n")
    if not durations:
        print("Il faut au moins 2 processus pour mesurer le réseau.")
        return
    print(f"Un message entre les processus 0 et {ping_pong.last} :")
    print(f"{'octets':>12} {'durée':>12} {'débit':>14}")
    for size, duration in zip(options.sizes, durations, strict=True):
        print(f"{size:>12} {format_duration(duration):>12} {size / duration / 1e6:>9.1f} Mo/s")


if __name__ == "__main__":
    main()
