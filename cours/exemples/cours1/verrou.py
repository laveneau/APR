"""Un verrou actif (*spinlock*) sur GPU, avec compare-and-swap (cours 1, §2.5).

``gpu.atomic.cas(tableau, i, attendu, nouveau)`` lit la case, y écrit
``nouveau`` si elle vaut ``attendu``, et retourne l'ancienne valeur, le tout de
façon indivisible. Ici, ``0`` signifie « libre » et ``1`` « pris ».

**Attention.** Sur un GPU, les threads d'un même groupe SIMD (*warp* de 32
threads chez NVIDIA, *SIMD-group* chez Apple) avancent ensemble : si deux
d'entre eux se disputent le verrou, celui qui l'a pris peut attendre que
l'autre sorte de sa boucle... qui attend le verrou. Interblocage ! On ne laisse
donc qu'**un thread par bloc** prendre le verrou.

**Attention (bis).** Le verrou garantit qu'un seul bloc est dans la section
critique, mais pas que ce bloc **voit** les écritures du précédent : chaque
cœur du GPU a son cache, et une lecture ordinaire peut y trouver une valeur
périmée. En CUDA, on ajoute une barrière mémoire (``__threadfence()``) ; unigpu
n'en propose pas, alors on lit et on écrit la donnée protégée avec des
opérations atomiques, qui passent toujours par la mémoire commune. Avec
``counter[0] = counter[0] + 1``, Metal compte environ 160 blocs sur 10 000.

    python -m exemples.cours1.verrou --device metal
"""

from __future__ import annotations

import argparse

import numpy as np
import unigpu as gpu


@gpu.jit(device=True)
def lock(mutex):
    """Attend que le verrou soit libre, et le prend."""
    # tant que le verrou était pris
    while gpu.atomic.cas(mutex, 0, 0, 1) != 0:
        pass


@gpu.jit(device=True)
def unlock(mutex):
    """Rend le verrou."""
    gpu.atomic.exch(mutex, 0, 0)  # remet 0 (libre)


@gpu.jit
def count_blocks(mutex, counter):
    """Dans chaque bloc, le thread 0 ajoute 1 au compteur."""
    if gpu.threadIdx.x == 0:  # un seul thread par bloc !
        lock(mutex)
        # section critique : lecture...
        value = gpu.atomic.add(counter, 0, 0)
        gpu.atomic.exch(counter, 0, value + 1)  # ... puis écriture
        unlock(mutex)


def count_with_lock(nb_blocks: int, threads_per_block: int = 64) -> int:
    """Lance ``nb_blocks`` blocs, et retourne le compteur."""
    mutex = gpu.to_device(np.zeros(1, np.int32))
    counter = gpu.to_device(np.zeros(1, np.int32))
    count_blocks[nb_blocks, threads_per_block](mutex, counter)
    return int(counter.copy_to_host()[0])


def main() -> None:
    """Vérifie qu'aucun bloc n'a été oublié."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device", default=None, help="sim, metal, cuda, opencl"
    )
    parser.add_argument("--blocks", type=int, default=1000)
    arguments = parser.parse_args()
    if arguments.device:
        gpu.select_device(arguments.device)
    print(
        f"{gpu.get_current_device()} : {count_with_lock(arguments.blocks)} blocs comptés "
        f"sur {arguments.blocks}"
    )


if __name__ == "__main__":
    main()
