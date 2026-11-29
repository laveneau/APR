"""Exercice 5 : nombres premiers jumeaux, avec deux moniteurs.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

import threading

from opp.exercise import StudentWork


def is_prime(n: int) -> bool:
    """Test volontairement lent : le temps de calcul dépend beaucoup de n."""
    if n < 2:
        return False
    for d in range(2, n):
        if n % d == 0:
            return False
    return True


class IntervalMonitor:
    """Distribue les nombres à tester, de start à end inclus."""
    # TODO


class TwinsMonitor:
    """Stocke les couples trouvés par les threads."""
    # TODO


class TwinPrimes(StudentWork):
    def is_implemented(self) -> bool:
        return False

    def __call__(self, start: int, end: int, nb_threads: int) -> list[tuple[int, int]]:
        # TODO : la liste triée des couples (n, n + 2) de nombres premiers,
        # avec n entre start et end inclus
        return []
