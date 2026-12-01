"""Les couches du réseau, et les noyaux fournis pour l'apprentissage.

Les couches reçoivent leurs calculs : elles n'ont pas à changer quand vous écrivez
un nouveau noyau.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from functools import cache
from typing import Any, Protocol

import numpy as np
import unigpu as gpu

from opp.gpu import Pattern, nb_blocks

#: un tableau sur le GPU (ou un tableau NumPy, pour vérifier l'exercice 4)
Array = Any


class Layer(ABC):
    """Une couche, qui garde sa dernière entrée : son apprentissage en a besoin.

    ``delta`` est le gradient de l'erreur selon la **sortie** de la couche.
    """

    @abstractmethod
    def forward(self, inputs: Array) -> Array:
        """La sortie de la couche."""

    @abstractmethod
    def backward(self, delta: Array) -> Array:
        """Le gradient selon l'**entrée**, calculé avec les poids actuels."""

    @abstractmethod
    def update(self, delta: Array, rate: float) -> None:
        """Corrige les poids, si la couche en a."""


# ---- les calculs donnés aux couches ----------------------------------------------

class DenseStep(Protocol):
    """Calcule ``result`` à partir de ``values`` et des poids."""

    def __call__(self, values: Array, weights: Array, result: Array, /) -> None:
        """Remplit ``result``."""


class ReluSteps(Protocol):
    """Les deux calculs de la couche ReLU."""

    def forward(self, inputs: Array, outputs: Array, /) -> None:
        """Remplit ``outputs`` avec la sortie de la couche."""

    def backward(self, inputs: Array, delta: Array, result: Array, /) -> None:
        """Remplit ``result`` avec le gradient selon l'entrée."""


# ---- les noyaux fournis -----------------------------------------------------------

class DenseUpdate(Pattern):
    """Retire ``rate`` fois son gradient à chaque poids. La dernière ligne des poids
    contient les biais.
    """

    @staticmethod
    @cache
    def kernel():
        """Le noyau : un thread par poids."""

        @gpu.jit
        def dense_update(inputs, delta, weights, rate):
            index = gpu.grid(1)
            if index < weights.size:
                k = index // weights.shape[1]
                j = index % weights.shape[1]
                total = gpu.float32(0)
                for i in range(inputs.shape[0]):
                    if k < inputs.shape[1]:
                        total += inputs[i, k] * delta[i, j]
                    else:
                        total += delta[i, j]
                weights[k, j] -= rate * total

        return dense_update

    def __call__(self, inputs: Array, delta: Array, weights: Array, rate: float) -> None:
        """Corrige tous les poids."""
        kernel = self.kernel()
        kernel[nb_blocks(weights.size, self.threads), self.threads](
            inputs, delta, weights, np.float32(rate))


class SoftmaxGradient(Pattern):
    """Le gradient de l'erreur (l'entropie croisée moyenne) selon les scores."""

    @staticmethod
    @cache
    def kernel():
        """Le noyau : un thread par image."""

        @gpu.jit
        def softmax_gradient(scores, labels, delta):
            i = gpu.grid(1)
            if i < scores.shape[0]:
                biggest = scores[i, 0]
                for j in range(scores.shape[1]):
                    biggest = max(biggest, scores[i, j])
                total = gpu.float32(0)
                for j in range(scores.shape[1]):
                    # retirer le maximum évite les nombres trop grands
                    delta[i, j] = math.exp(scores[i, j] - biggest)
                    total += delta[i, j]
                for j in range(scores.shape[1]):
                    value = delta[i, j] / total
                    if j == labels[i]:
                        value -= gpu.float32(1)
                    delta[i, j] = value / gpu.float32(scores.shape[0])

        return softmax_gradient

    def __call__(self, scores: Array, labels: Array) -> Array:
        """Le gradient, dans un nouveau tableau."""
        kernel = self.kernel()
        delta = gpu.device_array(scores.shape, np.float32)
        kernel[nb_blocks(scores.shape[0], self.threads), self.threads](scores, labels, delta)
        return delta


# ---- les couches ------------------------------------------------------------------

def random_weights(nb_inputs: int, nb_outputs: int, rng: np.random.Generator) -> np.ndarray:
    """Les poids d'une couche dense avant l'apprentissage ; les biais sont nuls."""
    weights = rng.normal(0, math.sqrt(2 / nb_inputs), (nb_inputs + 1, nb_outputs))
    weights[-1] = 0
    return weights.astype(np.float32)


class Dense(Layer):
    """Relie chaque entrée à chaque sortie.

    :param weights: une ligne par entrée, puis la ligne des biais ; une colonne par sortie.
    """

    def __init__(self, weights: np.ndarray, forward: DenseStep, backward: DenseStep) -> None:
        self.weights = gpu.to_device(weights)
        self._forward, self._backward, self._update = forward, backward, DenseUpdate()

    def forward(self, inputs: Array) -> Array:
        """La sortie de la couche ; l'entrée est gardée."""
        self._inputs = inputs
        outputs = gpu.device_array((inputs.shape[0], self.weights.shape[1]), np.float32)
        self._forward(inputs, self.weights, outputs)
        return outputs

    def backward(self, delta: Array) -> Array:
        """Le gradient selon l'entrée, dans un nouveau tableau."""
        result = gpu.device_array(self._inputs.shape, np.float32)
        self._backward(delta, self.weights, result)
        return result

    def update(self, delta: Array, rate: float) -> None:
        """Corrige les poids et les biais."""
        self._update(self._inputs, delta, self.weights, rate)


class Relu(Layer):
    """Remplace les valeurs négatives par 0."""

    def __init__(self, steps: ReluSteps) -> None:
        self._steps = steps

    def forward(self, inputs: Array) -> Array:
        """La sortie de la couche ; l'entrée est gardée."""
        self._inputs = inputs
        outputs = gpu.device_array(inputs.shape, np.float32)
        self._steps.forward(inputs, outputs)
        return outputs

    def backward(self, delta: Array) -> Array:
        """Le gradient selon l'entrée, dans un nouveau tableau."""
        result = gpu.device_array(delta.shape, np.float32)
        self._steps.backward(self._inputs, delta, result)
        return result

    def update(self, delta: Array, rate: float) -> None:
        """Rien à faire : cette couche n'a pas de poids."""
