"""Partie commune des exercices : les processus forment un anneau."""

from __future__ import annotations

from opp.mpi import Communicator, Ring
from opp.mpi_exercise import MpiExercise


def ring_of(comm):
    """L'anneau formé par tous les processus de ``comm``."""
    return Ring(Communicator(comm))


def sum_problem(ring, result, compute):
    """Vérifie une somme, connue du dernier processus seulement.

    :param compute: calcule la somme attendue. Seul le dernier processus l'appelle.
    """
    if ring.next:
        return None if result is None else "votre fonction doit retourner None"
    if not isinstance(result, float):
        return f"votre fonction doit retourner un nombre, et non {result!r}"
    expected = compute()
    return None if abs(result - expected) < 1e-9 else f"{result} au lieu de {expected}"


class SizedExercise(MpiExercise):
    """Un exercice mesuré par ``benchmark.py`` : on peut changer la taille des données."""

    size = 1 << 24

    def add_arguments(self, parser):
        """Ajoute le choix de la taille."""
        super().add_arguments(parser)
        parser.add_argument("--size", type=int, default=self.size,
                            help="nombre d'entiers à diffuser, ou de termes pour pi")

    def read_arguments(self, arguments):
        """Retient aussi cette taille, qui vaut au moins 1."""
        super().read_arguments(arguments)
        self.size = max(1, arguments.size)
