"""L'apprentissage, par paquets d'images tirées au hasard."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Protocol

import numpy as np
import unigpu as gpu

from digits import Digits, DigitSource, MnistFiles, SegmentDigits, shifted
from features import Features
from layers import Array, Layer, SoftmaxGradient
from models import Model, Work
from opp.chrono import format_duration, measure
from opp.gpu import GpuChrono, Pattern, nb_blocks

#: le gradient de l'erreur selon les scores (paramètres : scores, chiffres)
LossGradient = Callable[[Array, Array], Array]


class Trainable(Protocol):
    """Ce que l'apprentissage utilise d'un réseau."""

    def forward(self, inputs: Array, /) -> Array:
        """Les scores de chaque image."""

    def train_batch(self, inputs: Array, labels: Array, rate: float, /) -> None:
        """Corrige les poids avec un paquet d'images."""


class NetworkWork(Work, Protocol):
    """L'exercice 4."""

    def __call__(self, layers: Sequence[Layer], loss_gradient: LossGradient,
                 /) -> Trainable:
        """Construit un réseau avec ces couches."""


class GatherRows(Pattern):
    """Copie les lignes choisies d'une matrice."""

    @staticmethod
    @cache
    def kernel():
        """Le noyau : un thread par valeur copiée."""

        @gpu.jit
        def gather_rows(source, rows, result):
            index = gpu.grid(1)
            if index < result.size:
                i = index // result.shape[1]
                j = index % result.shape[1]
                result[i, j] = source[rows[i], j]

        return gather_rows

    def __call__(self, source: Array, rows: Array, result: Array) -> None:
        """Copie dans ``result`` les lignes ``rows`` de ``source``."""
        kernel = self.kernel()
        kernel[nb_blocks(result.size, self.threads), self.threads](source, rows, result)


class Trainer:
    """Entraîne un réseau.

    :param batch: le nombre d'images d'un paquet.
    :param rate: le pas d'apprentissage.
    """

    def __init__(self, network: Trainable, batch: int, rate: float) -> None:
        self._network, self._batch, self._rate = network, batch, rate
        self._gather = GatherRows()

    def epoch(self, features: Array, labels: np.ndarray, rng: np.random.Generator) -> None:
        """Utilise chaque image une fois, dans un ordre tiré au hasard."""
        order = rng.permutation(len(labels)).astype(np.int32)
        for start in range(0, len(order), self._batch):
            rows = order[start:start + self._batch]
            inputs = gpu.device_array((rows.size, features.shape[1]), np.float32)
            self._gather(features, gpu.to_device(rows), inputs)
            self._network.train_batch(inputs, gpu.to_device(labels[rows]), self._rate)


def accuracy(network: Trainable, features: Array, labels: np.ndarray) -> float:
    """La proportion d'images reconnues."""
    scores = network.forward(features).copy_to_host()
    return float(np.mean(scores.argmax(axis=1) == labels))


@dataclass(frozen=True)
class Options:
    """Les réglages de l'apprentissage.

    :param rate: le pas d'apprentissage (``None`` : celui du réseau).
    :param shift: les décalages à essayer à la fin, en pixels.
    :param mnist: le dossier des fichiers de MNIST (``None`` : des chiffres calculés).
    """

    model: str
    epochs: int = 5
    batch: int = 64
    rate: float | None = None
    shift: Sequence[int] = ()
    training: int = 5000
    test: int = 1000
    mnist: str | None = None

    def source(self) -> DigitSource:
        """Les images choisies : MNIST, ou des chiffres dessinés."""
        if self.mnist is not None:
            return MnistFiles(self.mnist)
        return SegmentDigits(self.training, self.test)


class TrainingProgram:
    """Entraîne le réseau choisi, puis le teste avec d'autres images.

    :param models: les réseaux, avec leur nom ; le premier est celui par défaut.
    :param create_network: l'exercice 4.
    """

    def __init__(self, models: Mapping[str, Model], create_network: NetworkWork,
                 output: Callable[[str], None] = print) -> None:
        self._models = models
        self._create_network = create_network
        self._output = output

    def main(self, argv: Sequence[str] | None = None) -> int:
        """Lit les options et lance l'apprentissage ; retourne le code de sortie."""
        options = self._read(argv)
        missing = self._missing(options.model)
        if missing:
            self._output(f"Pour entraîner le réseau {options.model}, écrivez d'abord"
                         f" les exercices : {', '.join(map(str, missing))}")
            return 1
        try:
            training, test = options.source().training(), options.source().test()
        except FileNotFoundError as error:
            self._output(f"Fichier introuvable : {error}")
            return 1
        self.train(options, training, test)
        return 0

    def train(self, options: Options, training: Digits, test: Digits) -> list[float]:
        """Les proportions d'images de test reconnues : avant, puis après chaque époque."""
        model, rng = self._models[options.model], np.random.default_rng(0)
        extract = model.features()
        features, labels = extract(training[0]), training[1]
        test_features = extract(test[0])
        network = self._create_network(model.layers(features.shape[1], rng), SoftmaxGradient())
        results = [accuracy(network, test_features, test[1])]
        self._output(f"{options.model} : {len(labels)} images, {features.shape[1]} valeurs par"
                     f" image, sur {gpu.get_current_device()}")
        self._output(f"avant l'apprentissage : {results[0]:.1%} des images de test reconnues")
        rate = model.rate if options.rate is None else options.rate
        trainer = Trainer(network, options.batch, rate)
        for epoch in range(1, options.epochs + 1):
            duration = measure(lambda: trainer.epoch(features, labels, rng), 1, GpuChrono()).best
            results.append(accuracy(network, test_features, test[1]))
            self._output(f"époque {epoch} : {format_duration(duration):>9}, {results[-1]:.1%}")
        for message in self._shifted_results(options.shift, extract, network, test):
            self._output(message)
        return results

    @staticmethod
    def _shifted_results(distances: Sequence[int], extract: Features, network: Trainable,
                         test: Digits) -> Iterator[str]:
        """La proportion d'images reconnues, pour chaque décalage."""
        for distance in distances:
            images = shifted(test[0], distance, np.random.default_rng(1))
            result = accuracy(network, extract(images), test[1])
            yield f"images décalées d'au plus {distance} pixel(s) : {result:.1%}"

    def _missing(self, model: str) -> list[int]:
        """Les exercices à écrire avant d'entraîner ce réseau."""
        works = {**self._models[model].works(), 4: self._create_network}
        return sorted(number for number, work in works.items() if not work.is_implemented())

    def _read(self, argv: Sequence[str] | None) -> Options:
        """Lit les options de la commande."""
        parser = argparse.ArgumentParser(description="Reconnaître des chiffres")
        parser.add_argument("--device", help="sim, metal, cuda, opencl...")
        parser.add_argument("--model", choices=self._models, default=next(iter(self._models)),
                            help="le réseau à entraîner")
        parser.add_argument("--epochs", type=int, default=Options.epochs,
                            help="nombre de passages sur toutes les images")
        parser.add_argument("--batch", type=int, default=Options.batch,
                            help="nombre d'images d'un paquet")
        parser.add_argument("--rate", type=float, help="pas d'apprentissage")
        parser.add_argument("--shift", type=int, nargs="+", default=Options.shift,
                            help="décalages des images de test à essayer, en pixels")
        parser.add_argument("--training", type=int, default=Options.training,
                            help="nombre d'images calculées pour apprendre")
        parser.add_argument("--test", type=int, default=Options.test,
                            help="nombre d'images calculées pour tester")
        parser.add_argument("--mnist", help="dossier des fichiers de MNIST")
        values = vars(parser.parse_args(argv))
        device = values.pop("device")
        if device:
            gpu.select_device(device)
        return Options(**values)
