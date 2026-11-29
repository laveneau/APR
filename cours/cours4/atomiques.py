"""Opérations atomiques et contention (cours 4, section 4.1.2 et 4.4).

Un distributeur de tickets, trois façons de faire une somme, et deux histogrammes :

* ``take_ticket`` : ``gpu.atomic.add`` retourne l'ancienne valeur, donc chaque
  thread obtient un numéro différent ;
* ``atomic_sum`` : chaque thread ajoute sa valeur à la même case, avec
  ``gpu.atomic.add`` : juste, mais tous les threads se disputent une case ;
* ``block_atomic_sum`` : chaque bloc fait sa somme en mémoire partagée (une
  case par bloc), puis un seul thread par bloc l'ajoute à la case globale ;
* :class:`opp.gpu.Reduce` : la réduction en arbre, sans aucune atomique ;
* :class:`opp.gpu.AtomicHistogram` et :class:`opp.gpu.Histogram`, sur des octets
  uniformes puis tous égaux (contention maximale), avec plusieurs nombres de
  threads et de blocs : une seule configuration ne suffit pas pour conclure !

    python atomiques.py --device metal --size 268435456      # 1 Go de données
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import unigpu as gpu

from opp.gpu import (
    AtomicHistogram,
    GpuChrono,
    Histogram,
    Reduce,
    nb_blocks,
)


@gpu.jit
def take_ticket(counter, tickets):
    i = gpu.grid(1)
    if i < tickets.size:
        tickets[i] = gpu.atomic.add(counter, 0, 1)  # l'ancienne valeur


@gpu.jit
def atomic_sum(values, total):
    i = gpu.grid(1)
    if i < values.size:
        gpu.atomic.add(total, 0, values[i])


@gpu.jit
def block_atomic_sum(values, total):
    partial = gpu.shared.array(1, np.int32)
    if gpu.threadIdx.x == 0:
        partial[0] = 0
    gpu.syncthreads()
    i = gpu.grid(1)
    if i < values.size:
        # en mémoire partagée : rapide
        gpu.atomic.add(partial, 0, values[i])
    gpu.syncthreads()
    if gpu.threadIdx.x == 0:
        # un seul accès global par bloc
        gpu.atomic.add(total, 0, partial[0])


def addition(a, b):
    return a + b


def to_bin(value):
    return value  # un octet est déjà un numéro de case, entre 0 et 255


def summed(kernel, values: gpu.DeviceArray, threads: int = 256) -> int:
    total = gpu.to_device(np.zeros(1, np.int32))
    kernel[nb_blocks(values.size, threads), threads](values, total)
    return int(total.copy_to_host()[0])


def timed(
    function: Callable[[], Any], repeat: int = 7
) -> tuple[Any, float]:
    """Le résultat de ``function()`` et son meilleur temps en ms (après
    un essai à blanc)."""
    result, best = function(), float("inf")
    for _ in range(repeat):
        with GpuChrono() as chrono:
            result = function()
        best = min(best, chrono.elapsed_milliseconds())
    return result, best


def counts(
    pattern: AtomicHistogram | Histogram, data: gpu.DeviceArray
) -> np.ndarray:
    return pattern(data).copy_to_host()


def compare_sums(size: int) -> None:
    values = gpu.to_device(np.ones(size, np.int32))
    for threads in (32, 256, 1024):
        for name, function in [
            (
                "atomique globale",
                lambda t=threads: summed(atomic_sum, values, t),
            ),
            (
                "atomique par bloc",
                lambda t=threads: summed(block_atomic_sum, values, t),
            ),
            (
                "Reduce",
                lambda t=threads: int(Reduce(addition, t)(values, 0)),
            ),
        ]:
            result, duration = timed(function)
            print(
                f"somme, {threads:4} threads, {name:<17} : {duration:7.2f} ms"
                f"  (juste : {result == size})"
            )


def compare_histograms(size: int) -> None:
    rng = np.random.default_rng(0)
    for data_name, data in [
        ("uniformes", rng.integers(0, 256, size, np.uint8)),
        ("tous égaux", np.full(size, 7, np.uint8)),
    ]:
        expected = np.bincount(data, minlength=256)
        device_data = gpu.to_device(data)
        patterns = [
            (
                f"atomique globale, {threads} threads",
                AtomicHistogram(to_bin, 256, threads),
            )
            for threads in (256, 1024)
        ]
        patterns += [
            (
                f"mémoire partagée, {blocks} blocs",
                Histogram(to_bin, 256, 256, blocks),
            )
            for blocks in (64, 256, 1024, 4096, 16384)
        ]
        automatic = Histogram(to_bin, 256)
        patterns.append(
            (
                f"par défaut ({automatic.block_count(size)} blocs)",
                automatic,
            )
        )
        for name, pattern in patterns:
            histogram, duration = timed(
                partial(counts, pattern, device_data)
            )
            print(
                f"octets {data_name:<10}, {name:<31} : {duration:7.2f} ms"
                f"  (juste : {np.array_equal(histogram, expected)})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--size",
        type=int,
        default=1 << 24,
        help="nombre d'entiers de 4 octets (les histogrammes : 4 fois plus d'octets)",
    )
    options = parser.parse_args()
    if options.device:
        gpu.select_device(options.device)
    compare_sums(options.size)
    compare_histograms(4 * options.size)


if __name__ == "__main__":
    main()
