"""Premiers noyaux GPU avec unigpu (cours 4, section 2).

Sur le premier GPU trouvé, puis sur le simulateur (où print est autorisé) :

    python -m exemples.cours4.premiers_noyaux
    python -m exemples.cours4.premiers_noyaux --device sim
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import unigpu as gpu


@gpu.jit
def hello():
    """Chaque thread affiche ses numéros."""
    print("thread", gpu.threadIdx.x, "du bloc", gpu.blockIdx.x)


@gpu.jit
def init_arrays(a, b):
    """Chaque thread remplit une case de chaque tableau."""
    tid = gpu.threadIdx.x
    a[tid] = tid  # 0, 1, ..., 1023
    b[tid] = 1024 - tid  # 1024, 1023, ..., 1


@gpu.jit
def add_small(a, b, c):
    """Additionne deux tableaux, avec un seul bloc."""
    tid = gpu.threadIdx.x  # un seul bloc : le numéro du thread suffit
    c[tid] = a[tid] + b[tid]


@gpu.jit
def add_large(a, b, c):
    """Additionne deux tableaux, avec autant de blocs qu'il faut."""
    # c'est gpu.grid(1)
    i = gpu.blockIdx.x * gpu.blockDim.x + gpu.threadIdx.x
    if i < c.size:  # garde-fou : le dernier bloc déborde
        c[i] = a[i] + b[i]


def small_example() -> np.ndarray:
    """Un bloc de 1024 threads : initialisation et somme, tout sur le
    GPU."""
    a = gpu.device_array(1024, np.float32)
    b = gpu.device_array(1024, np.float32)
    c = gpu.device_array(1024, np.float32)
    init_arrays[1, 1024](a, b)
    add_small[1, 1024](a, b, c)
    return c.copy_to_host()  # attend la fin des noyaux, puis copie


def add_vectors(
    a: np.ndarray, b: np.ndarray, threads: int = 256
) -> np.ndarray:
    """``a + b`` sur le GPU : copie vers le GPU, noyau, copie vers
    l'hôte."""
    d_a = gpu.to_device(a)
    d_b = gpu.to_device(b)
    d_c = gpu.device_array_like(d_a)
    blocks = (a.size + threads - 1) // threads
    add_large[blocks, threads](d_a, d_b, d_c)
    return d_c.copy_to_host()


def main() -> None:
    """Lance les exemples sur le GPU choisi."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--device", default=None, help="sim, metal, cuda, opencl..."
    )
    parser.add_argument("--size", type=int, default=1 << 24)
    options = parser.parse_args()
    if options.device:
        gpu.select_device(options.device)
    gpu.detect()

    # print n'existe que sur le simulateur
    if gpu.get_current_device().backend == "sim":
        hello[2, 5]()
        gpu.synchronize()
    print("C =", small_example()[:4], "...")

    rng = np.random.default_rng(0)
    a = rng.random(options.size, np.float32)
    b = rng.random(options.size, np.float32)
    start = time.perf_counter()
    c = add_vectors(a, b)
    duration = time.perf_counter() - start
    print(
        f"{options.size} additions en {duration * 1e3:.1f} ms (transferts compris) ;"
        f" juste : {np.array_equal(c, a + b)}"
    )


if __name__ == "__main__":
    main()
