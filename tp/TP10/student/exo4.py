"""Exercice 4 : le réseau.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from opp.exercise import StudentWork


class Network:
    """Des couches, utilisées l'une après l'autre.

    ``loss_gradient(scores, labels)`` retourne le gradient de l'erreur selon les
    scores, c'est-à-dire selon la sortie de la dernière couche.
    """

    def __init__(self, layers, loss_gradient) -> None:
        self.layers = layers
        self.loss_gradient = loss_gradient

    def forward(self, inputs):
        """Les scores : la sortie de la dernière couche."""
        # TODO
        raise NotImplementedError

    def train_batch(self, inputs, labels, rate) -> None:
        """Corrige les poids de toutes les couches, avec un paquet d'images."""
        # TODO
        raise NotImplementedError


class NetworkWork(StudentWork):
    """Le travail de l'exercice 4, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, layers, loss_gradient):
        """Construit un réseau avec ces couches."""
        return Network(layers, loss_gradient)
