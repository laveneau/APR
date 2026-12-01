"""Un moniteur : les données, le verrou qui les protège, et des conditions (cours 1, §2.7).

Chaque méthode publique s'exécute en exclusion mutuelle. La condition
``_changed`` permet à un thread d'attendre que la température franchisse un
seuil : ``wait_for`` libère le verrou pendant l'attente et le reprend avant de
revenir, puis reteste le prédicat (un réveil ne garantit rien).

    >>> import threading
    >>> sonde = TemperatureMonitor(20.0, Scale.CELSIUS)
    >>> alarme = threading.Thread(target=sonde.wait_above, args=(25.0,))
    >>> alarme.start()
    >>> sonde.set(26.0, Scale.CELSIUS)
    >>> alarme.join(timeout=5); alarme.is_alive()
    False
    >>> sonde.get()
    (26.0, <Scale.CELSIUS: 'C'>)
"""

from __future__ import annotations

import threading
from enum import Enum


class Scale(Enum):
    """Une échelle de température."""

    KELVIN = "K"
    CELSIUS = "C"
    FAHRENHEIT = "F"


class TemperatureMonitor:
    """Une température et son échelle, toujours cohérentes."""

    def __init__(self, value: float, scale: Scale) -> None:
        self._lock = threading.Lock()
        self._changed = threading.Condition(self._lock)
        self._value, self._scale = value, scale

    def get(self) -> tuple[float, Scale]:
        """La valeur et son échelle."""
        with self._lock:  # la valeur et l'échelle sont lues ensemble
            return self._value, self._scale

    def set(self, value: float, scale: Scale) -> None:
        """Change la valeur et son échelle."""
        with self._lock:  # ... et modifiées ensemble
            self._value, self._scale = value, scale
            # signal : réveille les threads en attente
            self._changed.notify_all()

    def wait_above(self, threshold: float) -> float:
        """Attend que la température dépasse ``threshold`` (même
        échelle)."""
        with self._lock:
            self._changed.wait_for(lambda: self._value > threshold)
            return self._value
