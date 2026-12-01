"""Les réseaux que l'on peut entraîner, à partir de vos exercices.

Pour ajouter un réseau, écrivez une nouvelle classe, puis ajoutez-la au
dictionnaire de ``train.py``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Protocol

import numpy as np

from digits import NB_CLASSES
from features import Convolution, ConvolutionFeatures, Features, PixelFeatures, Pooling
from layers import Dense, DenseStep, Layer, Relu, ReluSteps, random_weights


class Work(Protocol):
    """Un exercice."""

    def is_implemented(self) -> bool:
        """Vrai si l'exercice est écrit."""


class ConvolutionWork(Work, Convolution, Protocol):
    """L'exercice 1."""


class PoolingWork(Work, Pooling, Protocol):
    """L'exercice 2."""


class DenseWork(Work, DenseStep, Protocol):
    """L'exercice 3 ou l'exercice 7."""


class ReluWork(Work, ReluSteps, Protocol):
    """L'exercice 6."""


class Model(ABC):
    """Un réseau, et les valeurs qu'il reçoit pour chaque image."""

    #: le pas d'apprentissage, s'il n'est pas choisi par une option
    rate: float

    @abstractmethod
    def works(self) -> Mapping[int, Work]:
        """Les exercices qu'il utilise."""

    @abstractmethod
    def features(self) -> Features:
        """Ce qui transforme les images en valeurs pour le réseau."""

    @abstractmethod
    def layers(self, nb_inputs: int, rng: np.random.Generator) -> list[Layer]:
        """Des couches qui n'ont encore rien appris."""


class ConvolutionModel(Model):
    """Des filtres fixes et un max-pooling, puis une seule couche dense.

    ``backward`` ne sert à rien tant que la couche dense est la première du réseau.
    """

    rate = 0.05

    def __init__(self, convolution: ConvolutionWork, max_pool: PoolingWork,
                 forward: DenseWork, backward: DenseStep) -> None:
        self._convolution, self._max_pool = convolution, max_pool
        self._forward, self._backward = forward, backward

    def works(self) -> Mapping[int, Work]:
        """Les exercices 1, 2 et 3."""
        return {1: self._convolution, 2: self._max_pool, 3: self._forward}

    def features(self) -> Features:
        """Vos exercices 1 et 2, appliqués aux images."""
        return ConvolutionFeatures(self._convolution, self._max_pool)

    def layers(self, nb_inputs: int, rng: np.random.Generator) -> list[Layer]:
        """Une seule couche dense."""
        return [Dense(random_weights(nb_inputs, NB_CLASSES, rng), self._forward, self._backward)]


class PerceptronModel(Model):
    """Les pixels, puis deux couches denses séparées par ReLU (un MLP).

    :param hidden: le nombre de sorties de la première couche dense.
    """

    rate = 0.1

    def __init__(self, forward: DenseWork, relu: ReluWork, backward: DenseWork,
                 hidden: int = 128) -> None:
        self._forward, self._relu, self._backward = forward, relu, backward
        self._hidden = hidden

    def works(self) -> Mapping[int, Work]:
        """Les exercices 3, 6 et 7."""
        return {3: self._forward, 6: self._relu, 7: self._backward}

    def features(self) -> Features:
        """Les pixels, sans aucun calcul."""
        return PixelFeatures()

    def layers(self, nb_inputs: int, rng: np.random.Generator) -> list[Layer]:
        """Deux couches denses, séparées par ReLU."""
        first = random_weights(nb_inputs, self._hidden, rng)
        second = random_weights(self._hidden, NB_CLASSES, rng)
        return [Dense(first, self._forward, self._backward), Relu(self._relu),
                Dense(second, self._forward, self._backward)]
