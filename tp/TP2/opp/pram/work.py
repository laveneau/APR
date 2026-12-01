"""Les algorithmes que les étudiants écrivent dans des fichiers ``.pram``."""

from __future__ import annotations

from collections.abc import Sequence
from importlib.resources import files
from importlib.resources.abc import Traversable

from opp.exercise import StudentWork
from unipram import Algorithm, PramSyntaxError, explain

__all__ = ["PramWork", "UnreadableWorkError", "student_folder"]


def student_folder() -> Traversable:
    """Le dossier ``student`` du TP."""
    return files("student")


class UnreadableWorkError(Exception):
    """Un fichier ``.pram`` ne contient pas un algorithme."""


class PramWork(StudentWork):
    """Un algorithme dans un fichier ``.pram``, relu à chaque utilisation.

    :param calls: les algorithmes qu'il appelle. Il les reçoit comme derniers paramètres.
    """

    def __init__(self, path: Traversable, calls: Sequence[PramWork] = ()) -> None:
        self.name = path.name
        self.calls = tuple(calls)
        self._path = path

    def algorithm(self) -> Algorithm:
        """:raises UnreadableWorkError: si le fichier n'existe pas ou est mal écrit."""
        try:
            return Algorithm(self._path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            raise UnreadableWorkError(f"{self.name} : ce fichier n'existe pas") from None
        except UnicodeDecodeError:
            raise UnreadableWorkError(f"{self.name} : enregistrez ce fichier en "
                                      "UTF-8") from None
        except PramSyntaxError as error:
            raise UnreadableWorkError(f"{self.name}, {explain(error)}") from None

    def missing(self) -> list[str]:
        """Les fichiers qui restent à écrire. Un fichier mal écrit est déjà commencé."""
        names = [name for work in self.calls for name in work.missing()]
        try:
            return [*names, self.name] if self.algorithm().is_empty else names
        except UnreadableWorkError:
            return names

    def is_implemented(self) -> bool:
        """Vrai si tous les fichiers sont écrits."""
        return not self.missing()
