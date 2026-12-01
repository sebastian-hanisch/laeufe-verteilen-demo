"""Frisch simulierte Schichten als Beobachtungsquelle (Gegenprobe zum Vorrat: jede Schicht neu, nichts verschoben).

Lauf j der Verteilung v in der Wiederholung m ist die Schicht (m, j) aus dem Ereignissimulator `lfv_crn`. Unabhängig: die Ströme hängen zusätzlich an der Verteilung.
Gemeinsam: sie hängen nur an (Zufalls-Seed, m, j, Zweck). Die Schichten werden blockweise nachgerechnet, wenn ein Verfahren sie braucht."""

import numpy as np

import lfv_crn as CRN
import lfv_rng as R
import lfv_vehikel as V
import lfv_vorrat as W

ZWECK_FRISCH = 62
JE_WIEDERHOLUNG = 1024      # höchstens so viele Läufe je Verteilung und Wiederholung


def frische_stroeme(seed: int, schicht_ids, variante: int | None) -> np.ndarray:
    ids = np.asarray(schicht_ids, dtype=np.int64)[:, None]
    zweck = np.arange(4)[None, :]
    if variante is None:
        start = R.strom_start(seed, ZWECK_FRISCH, ids, zweck)
    else:
        start = R.strom_start(seed, ZWECK_FRISCH, variante, ids, zweck)
    return np.broadcast_to(start, (ids.size, 4)).copy()


class FrischQuelle:
    """Erträge (minus Kosten) frisch simulierter Schichten für die 15 Verteilungen; M Wiederholungen ab `wdh0`."""

    def __init__(self, seed: int, modus: str, M: int, wdh0: int = 0, block: int = 40):
        if modus not in W.MODI:
            raise ValueError("modus: unabhaengig oder gemeinsam")
        self.seed, self.modus, self.M, self.wdh0, self.block = seed, modus, M, wdh0, block
        self.verteilungen = W.verteilungen()
        self.k = len(self.verteilungen)
        self.daten = [np.empty((M, 0)) for _ in range(self.k)]
        self.simuliert = 0

    def starts(self, wdh, var):
        return np.zeros(np.broadcast(np.asarray(wdh), np.asarray(var)).shape, dtype=np.uint64)

    def _erweitern(self, v: int, bis: int):
        alt = self.daten[v].shape[1]
        neu = -(-bis // self.block) * self.block
        if neu > JE_WIEDERHOLUNG:
            raise ValueError("zu viele Läufe je Verteilung und Wiederholung")
        m = np.arange(self.wdh0, self.wdh0 + self.M, dtype=np.int64)
        ids = (m[:, None] * JE_WIEDERHOLUNG + np.arange(alt, neu)[None, :]).ravel()
        kosten = np.empty(ids.size)
        for a in range(0, ids.size, 20000):
            teil = ids[a:a + 20000]
            starts = frische_stroeme(self.seed, teil, None if self.modus == "gemeinsam" else v)
            kosten[a:a + 20000] = CRN.simuliere_je_zweck(self.verteilungen[v], starts)[0]
        self.simuliert += ids.size
        self.daten[v] = np.concatenate([self.daten[v], V.ertrag(kosten).reshape(self.M, neu - alt)], axis=1)

    def aus_start(self, start, var, j, wdh=None):
        wdh, var, j = np.broadcast_arrays(np.asarray(wdh), np.asarray(var), np.asarray(j))
        aus = np.empty(var.shape)
        for v in np.unique(var):
            maske = var == v
            hoechst = int(j[maske].max()) + 1
            if hoechst > self.daten[v].shape[1]:
                self._erweitern(int(v), hoechst)
            aus[maske] = self.daten[v][wdh[maske] - self.wdh0, j[maske]]
        return aus
