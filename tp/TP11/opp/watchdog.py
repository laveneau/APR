"""Un chien de garde : prévient quand un programme ne se termine pas."""

from __future__ import annotations

import threading
from collections.abc import Callable

__all__ = ["Watchdog"]


class Watchdog:
    """Appelle ``too_long`` si le bloc ``with`` dure plus de ``seconds`` secondes.

    ``too_long`` est appelée par un autre thread : celui du bloc ``with`` est
    peut-être bloqué.
    """

    def __init__(self, seconds: float, too_long: Callable[[], object]) -> None:
        self._timer = threading.Timer(seconds, too_long)
        self._timer.daemon = True  # n'empêche pas le programme de se terminer

    def __enter__(self) -> Watchdog:
        self._timer.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._timer.cancel()
