"""Exercice 4 : diffusion par paquets.

    mpiexec -n 4 python exo4.py --size 1000000 --packets 1 10 100
"""

from __future__ import annotations

import argparse
from functools import partial

from broadcast_exercise import BroadcastExercise
from opp.mpi_exercise import run_with_mpi


def packet_count(text):
    """Le nombre de paquets donné dans la commande."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("il faut au moins un paquet")
    return value


class Exercise4(BroadcastExercise):
    """Vérifie la diffusion par paquets, avec plusieurs nombres de paquets."""

    packets = (1, 10, 100, 1000)

    def add_arguments(self, parser):
        """Ajoute le choix des nombres de paquets."""
        super().add_arguments(parser)
        parser.add_argument("--packets", type=packet_count, nargs="+", default=self.packets,
                            help="les nombres de paquets à essayer")

    def read_arguments(self, arguments):
        """Retient aussi ces nombres."""
        super().read_arguments(arguments)
        self.packets = arguments.packets

    def broadcasts(self):
        """Une diffusion par nombre de paquets choisi."""
        return self.by_packets(self.packets)

    def other_broadcasts(self):
        """Des paquets inégaux, dont certains peuvent être vides."""
        # 3 ne divise pas 10 ni 1000, et il y a parfois moins d'entiers que de paquets
        return self.by_packets((1, 3, 20))

    def by_packets(self, counts):
        """Une diffusion par nombre de paquets."""
        return {f"{count} paquet(s)": partial(self.student, packets=count)
                for count in counts}


if __name__ == "__main__":
    from student.exo4 import PipelinedBroadcast

    run_with_mpi(Exercise4("4 (diffusion par paquets)", PipelinedBroadcast()))
