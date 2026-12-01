"""Les GPU utilisés par les tests : le simulateur, et le premier GPU trouvé.

La variable ``OPP_GPU`` change cette liste, par exemple ``OPP_GPU=sim,metal``.
Les tests vérifient les résultats, pas les durées : ils ne chauffent pas le GPU.
"""

from __future__ import annotations

import os

import pytest
import unigpu as gpu

from opp.gpu_exercise import GpuExercise


def _available(device: str) -> bool:
    """Vrai si unigpu peut utiliser ce GPU sur cette machine."""
    try:
        gpu.select_device(device)
    except Exception:  # l'erreur dépend du pilote
        return False
    return True


def _devices() -> list[str]:
    """Les GPU choisis par ``OPP_GPU``, ou le simulateur et un vrai GPU."""
    wanted = os.environ.get("OPP_GPU")
    if wanted is not None:
        return [device for device in wanted.split(",") if device]
    real = next(filter(_available, ("metal", "cuda", "opencl")), None)
    return ["sim"] + ([real] if real else [])


@pytest.fixture(params=_devices())
def gpu_device(request):
    """Le nom du GPU à utiliser : chaque test est lancé sur tous les GPU."""
    return request.param


@pytest.fixture(autouse=True)
def no_warmup(monkeypatch):
    """Aucun test ne chauffe le GPU : les durées ne comptent pas."""
    monkeypatch.setattr(GpuExercise, "warmup", 0.0)
