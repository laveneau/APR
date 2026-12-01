"""Exercice 4 : le réseau.

    python exo4.py

Cet exercice n'utilise pas le GPU. Vos gradients ne sont pas comparés à ceux d'un
autre programme : on les mesure, en modifiant chaque poids un tout petit peu.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from host_layers import FirstLayer, HostDense, HostRelu
from layers import Layer
from numpy_layers import numpy_dense, numpy_relu, numpy_softmax_gradient
from opp.exercise import Exercise, run_as_script

RATE = 0.5
TOLERANCE = 1e-6


def scores_of(weights: Sequence[np.ndarray], inputs: np.ndarray) -> np.ndarray:
    """La sortie de ces couches denses, séparées par ReLU."""
    first, *others = weights
    values = numpy_dense(inputs, first)
    for matrix in others:
        values = numpy_dense(numpy_relu(values), matrix)
    return values


def error_of(weights: Sequence[np.ndarray], inputs: np.ndarray, labels: np.ndarray) -> float:
    """L'erreur du réseau : l'entropie croisée moyenne."""
    scores = scores_of(weights, inputs)
    total = np.log(np.exp(scores).sum(axis=1))
    return float(np.mean(total - scores[np.arange(len(labels)), labels]))


def measured_gradient(weights: Sequence[np.ndarray], layer: int, inputs: np.ndarray,
                      labels: np.ndarray, step: float = 1e-5) -> np.ndarray:
    """Comment l'erreur change quand on modifie chaque poids de cette couche."""
    gradient = np.zeros_like(weights[layer])
    for index in np.ndindex(gradient.shape):
        errors = []
        for change in (step, -step):
            modified = [matrix.copy() for matrix in weights]
            modified[layer][index] += change
            errors.append(error_of(modified, inputs, labels))
        gradient[index] = (errors[0] - errors[1]) / (2 * step)
    return gradient


class NetworkCheck:
    """Un petit réseau à entraîner avec deux paquets d'images.

    :param sizes: le nombre d'entrées du réseau, puis le nombre de sorties de
        chaque couche dense.
    """

    def __init__(self, sizes: Sequence[int]) -> None:
        self._rng = np.random.default_rng(len(sizes))
        self._dense = [HostDense(self._rng.normal(size=(inputs + 1, outputs)))
                       for inputs, outputs in zip(sizes, sizes[1:], strict=False)]
        self._first = FirstLayer(self._dense[0])
        self._sizes = sizes
        count = len(self._dense)
        self.name = f"{count} couche{'s' * (count > 1)} dense{'s' * (count > 1)}"

    def layers(self) -> list[Layer]:
        """Les couches denses du réseau, séparées par des couches ReLU."""
        layers: list[Layer] = [self._first]
        for dense in self._dense[1:]:
            layers += [HostRelu(), dense]
        return layers

    def problem(self, create_network: Any) -> str | None:
        """Ce qui ne va pas (``None`` si tout est juste)."""
        network = create_network(self.layers(), numpy_softmax_gradient)
        return next(self._problems(network), None)

    def _problems(self, network: Any) -> Iterator[str]:
        """Les erreurs trouvées pendant l'apprentissage de deux paquets."""
        for number in (1, 2):
            for problem in self._batch_problems(network):
                yield f"{self.name}, paquet {number} : {problem}"
        if self._first.useless_gradient:
            yield (f"{self.name} : n'appelez pas backward sur la première couche,"
                   " car son entrée contient les données, qui ne changent pas")

    def _batch_problems(self, network: Any) -> Iterator[str]:
        """Les erreurs trouvées avec un paquet de données au hasard."""
        inputs = self._rng.normal(size=(6, self._sizes[0]))
        labels = self._rng.integers(0, self._sizes[-1], 6)
        weights = [dense.weights.copy() for dense in self._dense]
        scores = network.forward(inputs)
        if not (np.shape(scores) == (6, self._sizes[-1])
                and np.allclose(scores, scores_of(weights, inputs), atol=TOLERANCE)):
            yield "le résultat de forward est faux"
        try:
            network.train_batch(inputs, labels, RATE)
        except ValueError as error:
            yield f"un gradient n'a pas la bonne forme ({error})"
        else:
            yield from self._wrong_weights(weights, inputs, labels)

    def _wrong_weights(self, before: Sequence[np.ndarray], inputs: np.ndarray,
                       labels: np.ndarray) -> Iterator[str]:
        """Les couches dont les nouveaux poids sont faux."""
        for layer, dense in enumerate(self._dense):
            expected = before[layer] - RATE * measured_gradient(before, layer, inputs, labels)
            if not np.allclose(dense.weights, expected, atol=TOLERANCE):
                yield f"les poids de la couche dense {layer + 1} sont faux après l'apprentissage"


class Exercise4(Exercise[Any]):
    """Vérifie l'apprentissage de trois petits réseaux, avec NumPy."""

    def run(self, verbose: bool) -> None:
        """Prépare les réseaux à vérifier."""
        self.checks = [NetworkCheck(sizes) for sizes in ((4, 3), (4, 5, 3), (4, 6, 5, 3))]
        if verbose:
            for check in self.checks:
                self.say(f"\tRéseau à vérifier : {check.name}")

    def check(self) -> bool:
        """Affiche la première erreur trouvée, s'il y en a une."""
        problems = (check.problem(self.student) for check in self.checks)
        problem = next((problem for problem in problems if problem is not None), None)
        if problem is not None:
            self.say(f"\t{problem}")
        return problem is None


if __name__ == "__main__":
    from student.exo4 import NetworkWork

    run_as_script(Exercise4("4 (réseau)", NetworkWork()))
