"""Gemeinsame Fixtures und kleine Hilfen für die Tests."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class FeldQuelle:
    """Beobachtungsquelle aus einem festen Feld x[Wiederholung, Variante, Lauf] (für Handbeispiele und Gegenproben)."""

    def __init__(self, x):
        self.x = np.asarray(x, dtype=np.float64)

    def starts(self, wdh, var):
        return np.zeros(np.broadcast(np.asarray(wdh), np.asarray(var)).shape, dtype=np.uint64)

    def aus_start(self, start, var, j, wdh=None):
        wdh, var, j = np.broadcast_arrays(np.asarray(wdh), np.asarray(var), np.asarray(j))
        return self.x[wdh, var, j]


@pytest.fixture(scope="session")
def tabellen():
    return json.loads((ROOT / "data" / "lfv_tabellen.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def vorrat():
    import lfv_vorrat

    return lfv_vorrat.lade()
