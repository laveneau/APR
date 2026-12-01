"""Le SCAN utilisé par PARTITION et le tri (exercices 3 et 4).

Pour essayer votre propre SCAN, modifiez seulement ce fichier.
"""

from __future__ import annotations

from opp.gpu import InclusiveScan
from scan_operations import addition


def sum_scan(threads):
    """Un SCAN inclusif avec l'addition ; s'utilise ainsi : ``scan(source, result)``."""
    return InclusiveScan(addition, threads)
