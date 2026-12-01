"""Sequential Halving: in Runden messen und nach jeder Runde die schlechtere Hälfte streichen.

Original dieses Moduls: `laeufe-verteilen-demo`. Eine Kopie ersetzt nur das Präfix.

Regel (Karnin, Koren und Somekh 2013, Algorithmus 2): L = ⌈log2 k⌉ Runden. In Runde r bekommt jede der |S_r| verbliebenen Varianten t_r = ⌊T / (|S_r| · L)⌋ neue Läufe;
danach bleibt die bessere Hälfte (aufgerundet). Der Rundungsrest geht an die letzte Runde: t_L = ⌊(T - verbraucht) / |S_L|⌋. Gleichstände entscheidet das Los.

Zwei Fassungen:
* „je Runde“ (das Original): die Rangfolge einer Runde zählt nur die Läufe dieser Runde, auch der Endentscheid.
* „alle Läufe“ (Abwandlung): die Rangfolge zählt alle bisherigen Läufe der Variante. Dazu kann ein Vorlauf von n0 Läufen je Variante kommen; das restliche
  Budget wird dann wie oben verteilt.
Die Fehlerschranke des Originals gilt für Werte in [0, 1].

Alle Funktionen maximieren und rechnen über M Wiederholungen gleichzeitig."""

import math
from dataclasses import dataclass

import numpy as np

import lfv_los as L
import lfv_quellen as Q


def runden(k: int) -> int:
    """Zahl der Runden ⌈log2 k⌉ (für k >= 2)."""
    return max(1, math.ceil(math.log2(k)))


def halbierungsplan(k: int, T: int, n0: int = 0):
    """Liste (Zahl der Varianten, neue Läufe je Variante) je Runde und die verbrauchten Läufe (einschließlich Vorlauf n0·k)."""
    if k < 2 or T < k * max(n0, 1):
        raise ValueError("Sequential Halving braucht k >= 2 und mindestens einen Lauf je Variante")
    L_ = runden(k)
    budget = T - k * n0
    s, verbraucht, plan = k, 0, []
    for r in range(L_):
        t = budget // (s * L_)
        if r == L_ - 1:
            t = (budget - verbraucht) // s
        if t < 1 and n0 == 0:
            raise ValueError("Budget zu klein: eine Runde bekäme keinen Lauf")
        plan.append((s, t))
        verbraucht += s * t
        s = math.ceil(s / 2)
    return plan, verbraucht + k * n0


def behalte_beste(punkte, anzahl: int, los_start, position: int) -> np.ndarray:
    """Spaltenindizes der `anzahl` größten Werte je Zeile, Gleichstände per Los (Form (M, anzahl), beste zuerst)."""
    M, s = punkte.shape
    u = L.zahlen(los_start, position, s)
    return np.lexsort((u, -punkte), axis=1)[:, :anzahl]


def halbierungs_runde(q, wdh, rest, n, summe, t: int, alle: bool, los_start, position: int):
    """Eine Runde: jede Variante in `rest` (M, s) bekommt t neue Läufe. Gibt (bleibende Varianten, Rundenpunkte) zurück und schreibt n und summe fort."""
    M, s = rest.shape
    zeile = np.repeat(np.arange(M), s)
    var = rest.ravel()
    von = n[zeile, var]
    neu = Q.summen(q, wdh[zeile], var, von, von + t) if t > 0 else np.zeros(zeile.size)
    n[zeile, var] += t
    summe[zeile, var] += neu
    if alle:
        punkte = (summe[zeile, var] / np.maximum(n[zeile, var], 1)).reshape(M, s)
    else:
        punkte = (neu / max(t, 1)).reshape(M, s)
    bleibt = behalte_beste(punkte, math.ceil(s / 2), los_start, position)
    return np.take_along_axis(rest, bleibt, axis=1), punkte


@dataclass
class HalbierenErgebnis:
    wahl: np.ndarray        # (M,)
    n: np.ndarray           # (M, k)
    mittel: np.ndarray      # (M, k) Mittel aller Läufe je Variante
    spur: list | None       # nur bei M = 1 mit spur=True: je Runde ein Eintrag

    @property
    def laeufe(self):
        return self.n.sum(axis=1)


def halving_lauf(q, M: int, k: int, T: int, alle: bool = False, n0: int = 0, seed: int = 0, wdh0: int = 0, spur: bool = False) -> HalbierenErgebnis:
    """Sequential Halving mit Budget T über M Wiederholungen. `alle=True` wertet alle Läufe einer Variante; n0 > 0 (nur mit alle=True) ist ein Vorlauf."""
    if n0 and not alle:
        raise ValueError("ein Vorlauf gibt es nur in der Fassung mit allen Läufen")
    if spur and M != 1:
        raise ValueError("eine Spur gibt es nur für M = 1")
    plan, _ = halbierungsplan(k, T, n0)
    wdh = np.arange(wdh0, wdh0 + M, dtype=np.int64)
    los = L.starts(seed, L.ZWECK_HALBIEREN, wdh)
    n = np.zeros((M, k), dtype=np.int64)
    summe = np.zeros((M, k))
    if n0:
        zeile = np.repeat(np.arange(M), k)
        var = np.tile(np.arange(k), M)
        summe += Q.summen(q, wdh[zeile], var, 0, n0).reshape(M, k)
        n += n0
    rest = np.tile(np.arange(k), (M, 1))
    eintraege = [] if spur else None
    for r, (s, t) in enumerate(plan):
        vorher = rest.copy()
        rest, punkte = halbierungs_runde(q, wdh, rest, n, summe, t, alle, los, r * k)
        if spur:
            eintraege.append({"runde": r + 1, "dabei": vorher[0].copy(), "laeufe_neu": t, "punkte": punkte[0].copy(), "bleibt": rest[0].copy(),
                              "n": n[0].copy(), "mittel": np.where(n[0] > 0, summe[0] / np.maximum(n[0], 1), np.nan)})
    return HalbierenErgebnis(rest[:, 0].copy(), n, summe / np.maximum(n, 1), eintraege)
