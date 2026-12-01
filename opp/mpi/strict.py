"""Un communicateur qui révèle les interblocages (TP 11 à 13).

``Send`` peut rendre la main avant que le message soit reçu : MPI copie souvent les
petits messages. Un programme faux peut donc marcher avec de petits messages, puis
se bloquer avec de plus grands. MPI permet aussi à ``Send`` d'attendre le
destinataire : un programme juste doit donc marcher dans les deux cas.
"""

from __future__ import annotations

from typing import Any

from mpi4py import MPI

__all__ = ["StrictComm"]


class StrictComm(MPI.Intracomm):
    """Le même groupe de processus, mais un envoi attend toujours le destinataire.

    ``Ssend`` et ``Issend`` ne se terminent que si la réception a commencé.
    """

    _parts: list[StrictComm]  # les communicateurs créés à partir de celui-ci

    def __new__(cls, comm: MPI.Comm | None = None) -> StrictComm:
        # mpi4py crée aussi des communicateurs sans appeler __init__
        strict: StrictComm = super().__new__(cls, comm)
        strict._parts = []
        return strict

    def has_unread_message(self) -> bool:
        """Un message attend-il ce processus, ici ou dans un sous-groupe ?"""
        return self.Iprobe() or any(part.has_unread_message() for part in self._parts)

    def Send(self, buf: Any, dest: int, tag: int = 0) -> None:
        """Attend que la réception du message ait commencé."""
        self.Ssend(buf, dest, tag)

    def Isend(self, buf: Any, dest: int, tag: int = 0) -> MPI.Request:
        """L'envoi ne se termine qu'après le début de la réception."""
        return self.Issend(buf, dest, tag)

    def Dup(self, info: MPI.Info | None = None) -> StrictComm:
        """Une copie de ce communicateur, qui est stricte aussi."""
        return self._add(super().Dup(info))

    def Split(self, color: int = 0, key: int = 0) -> StrictComm:
        """Découpe ce communicateur ; les parties sont strictes aussi."""
        # mpi4py retourne sinon un communicateur ordinaire
        return self._add(StrictComm(super().Split(color, key)))

    def _add(self, part: StrictComm) -> StrictComm:
        """Retient ``part``, qu'il faudra libérer, et la retourne."""
        if part != MPI.COMM_NULL:
            self._parts.append(part)
        return part
