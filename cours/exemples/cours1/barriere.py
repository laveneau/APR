"""La barrière : des pas synchrones avec p threads (cours 1, §4.1).

Lissage itératif d'un signal : à chaque pas, chaque case prend la moyenne de
ses voisines, ``new[i] = (old[i-1] + old[i] + old[i+1]) / 3``. Chaque thread
traite un bloc de cases. Deux règles :

* deux tableaux (*double tampon*) : on lit ``old``, on écrit ``new`` ;
* une **barrière** à la fin de chaque pas : personne n'échange les tableaux ni
  ne commence le pas suivant avant que tous aient fini.

C'est exactement le pas synchrone de la PRAM du cours 2.

    >>> import numpy as np
    >>> signal = np.zeros(32); signal[16] = 3.0
    >>> np.allclose(smooth(signal, steps=5, nb_threads=4), smooth(signal, steps=5, nb_threads=1))
    True
"""

from __future__ import annotations

import threading

import numpy as np

from opp.threads import Barrier


class Smoother:
    """Deux tampons partagés par tous les threads, et une barrière."""

    def __init__(self, signal: np.ndarray, nb_threads: int) -> None:
        self.buffers = [signal.astype(float), signal.astype(float)]
        self.nb_threads = nb_threads
        self.barrier = Barrier(nb_threads)

    def run(self, rank: int, steps: int) -> None:
        """Le travail du thread ``rank`` : son bloc, à chaque pas."""
        n = self.buffers[0].size
        first = rank * n // self.nb_threads
        last = (rank + 1) * n // self.nb_threads
        for step in range(steps):
            old = self.buffers[step % 2]
            new = self.buffers[(step + 1) % 2]
            for i in range(first, last):
                left = old[i - 1] if i > 0 else old[i]
                right = old[i + 1] if i < n - 1 else old[i]
                new[i] = (left + old[i] + right) / 3.0
            # fin du pas : tout new est écrit
            self.barrier.arrive_and_wait()

    def result(self, steps: int) -> np.ndarray:
        """Le tampon qui contient le signal après ``steps`` pas."""
        return self.buffers[steps % 2]


def smooth(
    signal: np.ndarray, steps: int, nb_threads: int
) -> np.ndarray:
    """Lisse ``signal`` pendant ``steps`` pas, sans le modifier."""
    smoother = Smoother(signal, nb_threads)
    threads = [
        threading.Thread(target=smoother.run, args=(rank, steps))
        for rank in range(nb_threads)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return smoother.result(steps)


if __name__ == "__main__":
    signal = np.zeros(16)
    signal[8] = 16.0
    print(np.round(smooth(signal, steps=3, nb_threads=4), 2))
