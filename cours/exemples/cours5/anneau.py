"""Macro-communications sur un anneau unidirectionnel (cours 5, section 2.2).

Chaque patron est une classe, appliquée à un anneau (:class:`opp.mpi.Ring`) reçu
en paramètre : il n'utilise que ``send``, ``recv`` et ``isend``, et marche donc
aussi sur un :class:`opp.mpi.BidirRing`, une ligne ou une colonne d'un tore.

    mpiexec -n 4 python -m exemples.cours5.anneau --size 10000000 --packets 100
"""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from itertools import pairwise

import numpy as np

from opp.mpi import MPI, Ring


class Broadcast(ABC):
    """Diffusion : tous les processus reçoivent le contenu de ``buffer``
    chez ``root``."""

    @abstractmethod
    def __call__(
        self, ring: Ring, root: int, buffer: np.ndarray
    ) -> None:
        """Remplit ``buffer`` en place (chez ``root``, il n'est que
        lu)."""


class SimpleBroadcast(Broadcast):
    """Le message entier passe de processus en processus."""

    def __call__(
        self, ring: Ring, root: int, buffer: np.ndarray
    ) -> None:
        """Chaque processus passe le message au suivant."""
        if ring.rank != root:
            ring.recv(buffer)
        # le dernier ne renvoie pas le message à root
        if ring.next != root:
            ring.send(buffer)


class PipelinedBroadcast(Broadcast):
    """Le message est découpé en ``packets`` paquets, transmis à la
    chaîne."""

    def __init__(self, packets: int) -> None:
        self.packets = packets

    def __call__(
        self, ring: Ring, root: int, buffer: np.ndarray
    ) -> None:
        """Reçoit un paquet pendant qu'il envoie le précédent."""
        if not buffer.flags.c_contiguous:
            raise ValueError(
                "PipelinedBroadcast : le tableau doit être contigu"
            )
        if ring.size == 1:
            return
        # des vues, sans copie ; array_split accepte que packets ne
        # divise pas la taille
        packets = np.array_split(buffer.reshape(-1), self.packets)
        if ring.rank == root:
            for packet in packets:
                ring.send(packet)
        elif ring.next == root:  # le dernier ne fait que recevoir
            for packet in packets:
                ring.recv(packet)
        else:
            ring.recv(packets[0])
            for packet, following in pairwise(packets):
                # asynchrone : on envoie un paquet...
                request = ring.isend(packet)
                # ... pendant que l'on reçoit le suivant
                ring.recv(following)
                request.Wait()
            ring.send(packets[-1])


class Scatter:
    """Diffusion personnalisée : ``root`` envoie une ligne différente à
    chaque processus."""

    def __call__(
        self,
        ring: Ring,
        root: int,
        messages: np.ndarray | None,
        result: np.ndarray,
    ) -> None:
        """``messages`` (chez ``root`` seulement) a une ligne par
        processus."""
        if ring.rank == root:
            assert messages is not None
            for i in range(1, ring.size):  # le plus éloigné d'abord
                ring.send(messages[(root - i) % ring.size])
            result[...] = messages[root]  # une simple copie pour root
        else:
            received, sent = np.empty_like(result), np.empty_like(result)
            ring.recv(received)
            # messages à relayer
            for _ in range((root - ring.rank - 1) % ring.size):
                received, sent = sent, received
                request = ring.isend(sent)  # asynchrone : on envoie...
                ring.recv(received)  # ... pendant que l'on reçoit
                request.Wait()
            # le dernier message reçu est le mien
            result[...] = received


class AllGather:
    """Échange total : chaque processus envoie le même message à tous les
    autres."""

    def __call__(self, ring: Ring, message: np.ndarray) -> np.ndarray:
        """Retourne un tableau dont la ligne ``q`` est le message du
        processus ``q``."""
        messages = np.empty((ring.size, *message.shape), message.dtype)
        messages[ring.rank] = message
        for i in range(ring.size - 1):
            request = ring.isend(messages[(ring.rank - i) % ring.size])
            ring.recv(messages[(ring.rank - i - 1) % ring.size])
            request.Wait()
        return messages


class SumReduce:
    """Réduction par somme : le résultat n'est connu que de ``root``."""

    def __call__(
        self, ring: Ring, root: int, values: np.ndarray
    ) -> np.ndarray | None:
        """Retourne la somme chez ``root``, et ``None`` ailleurs."""
        total = values.copy()
        # le processus root + 1 commence sans recevoir
        if ring.previous != root:
            partial = np.empty_like(total)
            ring.recv(partial)
            total += partial
        if ring.rank != root:
            ring.send(total)
            return None
        return total


def main() -> None:
    """Compare les deux diffusions."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--size", type=int, default=10_000_000, help="nombre d'entiers"
    )
    parser.add_argument("--packets", type=int, default=100)
    options = parser.parse_args()

    ring = Ring()
    for name, broadcast in [
        ("simple", SimpleBroadcast()),
        (
            f"{options.packets} paquets",
            PipelinedBroadcast(options.packets),
        ),
    ]:
        durations = []
        for _ in range(5):
            buffer = np.full(
                options.size, 42 if ring.rank == 0 else 0, np.int32
            )
            ring.barrier()  # tout le monde part en même temps
            start = MPI.Wtime()
            broadcast(ring, 0, buffer)
            # la diffusion est finie quand le dernier a reçu
            ring.barrier()
            durations.append(MPI.Wtime() - start)
            assert (buffer == 42).all()
        if ring.rank == 0:
            print(
                f"diffusion {name:<14}: {min(durations) * 1e3:7.2f} ms"
            )


if __name__ == "__main__":
    main()
