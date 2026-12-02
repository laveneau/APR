"""Coalescence des accès mémoire (cours 4, section 3.2).

Le même noyau copie un tableau ; seul l'ordre des lectures change. Les
threads consécutifs ``i`` et ``i+1`` lisent des cases distantes de ``stride`` :
avec ``stride = 1``, un groupe de 32 threads lit 128 octets contigus, en un
seul accès ; avec un grand ``stride``, il faut un accès par thread.

    python -m exemples.cours4.coalescence --device metal
"""

from __future__ import annotations

import argparse

import numpy as np
import unigpu as gpu

from opp.gpu import GpuChrono, nb_blocks


@gpu.jit
def copy_with_stride(source, destination, log_stride, log_rows):
    """Chaque thread lit à ``stride`` cases du précédent."""
    i = gpu.grid(1)
    if i < destination.size:
        # j = (i % rows) * stride + i // rows, avec des puissances de 2 :
        # une division entière coûte des dizaines de cycles sur un GPU
        j = ((i & ((1 << log_rows) - 1)) << log_stride) + (i >> log_rows)
        destination[i] = source[j]


def strided_copy(
    source: gpu.DeviceArray,
    destination: gpu.DeviceArray,
    stride: int,
    threads: int = 256,
) -> None:
    """Copie de ``source`` ; ``stride`` et la taille sont des puissances
    de 2."""
    log_size, log_stride = (
        source.size.bit_length() - 1,
        stride.bit_length() - 1,
    )
    if (
        source.size != 1 << log_size
        or stride != 1 << log_stride
        or stride > source.size
    ):
        raise ValueError(
            "la taille et le pas doivent être des puissances de 2"
        )
    copy_with_stride[nb_blocks(source.size, threads), threads](
        source, destination, log_stride, log_size - log_stride
    )


def bandwidth(size: int, stride: int, repeat: int = 10) -> float:
    """Débit de la copie, en Go/s (lecture + écriture), en moyenne sur
    ``repeat`` copies."""
    source = gpu.to_device(np.arange(size, dtype=np.float32))
    destination = gpu.device_array_like(source)
    # compilation, et première écriture
    strided_copy(source, destination, stride)
    # on ne chronomètre pas les allocations !
    with GpuChrono() as chrono:
        for _ in range(repeat):
            strided_copy(source, destination, stride)
    return 2 * 4 * size * repeat / chrono.elapsed_milliseconds() / 1e6


def main() -> None:
    """Mesure le débit pour plusieurs écarts entre les lectures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default=None)
    parser.add_argument("--size", type=int, default=1 << 24)
    options = parser.parse_args()
    if options.device:
        gpu.select_device(options.device)
    for stride in (1, 2, 4, 8, 16, 32, 64):
        print(
            f"stride {stride:5} : {bandwidth(options.size, stride):7.1f} Go/s"
        )


if __name__ == "__main__":
    main()
