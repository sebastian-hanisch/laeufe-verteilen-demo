"""Los: der Zufall, den ein Verfahren selbst braucht (Gleichstände, Rest der Gleichverteilung, Ziehungen aus der Posterior).

Jede Wiederholung m hat je Zweck einen eigenen Teilstrom (Zufalls-Seed, Zweck, m); die Zahlen eines Schritts liegen an festen Positionen. Eine Wiederholung hängt
deshalb nicht davon ab, in welchen Blöcken gerechnet wird. Die Beobachtungen selbst kommen aus der Beobachtungsquelle und sind davon getrennt."""

import numpy as np

import lfv_rng as R

ZWECK_GLEICHSTAND = 91      # Gleichstände beim Wählen und Zuteilen
ZWECK_TOPTWO = 51           # Posterior-Ziehungen und Münze bei Top-Two
ZWECK_REST = 52             # Rest der Gleichverteilung
ZWECK_HALBIEREN = 53        # Gleichstände beim Aussieben im Sequential Halving


def starts(seed: int, zweck: int, wdh) -> np.ndarray:
    """Startzustände der Teilströme je Wiederholung."""
    return R.strom_start(seed, zweck, np.asarray(wdh, dtype=np.int64))


_G = np.uint64(0x9E3779B97F4A7C15)
_A = np.uint64(0xBF58476D1CE4E5B9)
_B = np.uint64(0x94D049BB133111EB)
_STUECK = 8192          # so viele Zahlen je Durchgang: der Zwischenspeicher bleibt klein


def zahlen(start, basis: int, anzahl: int) -> np.ndarray:
    """Gleichverteilte [len(start), anzahl] an den Positionen basis .. basis+anzahl-1.
    Dieselben Zahlen wie `lfv_rng.uniform_bei(start[:, None], Positionen)`, hier ohne Zwischenfelder in Blöcken gerechnet (viel verlangt bei Top-Two)."""
    start = np.asarray(start, dtype=np.uint64).reshape(-1, 1)
    versatz = (np.arange(basis, basis + anzahl, dtype=np.uint64) + np.uint64(1)) * _G
    with np.errstate(over="ignore"):
        z = start + versatz[None, :]
        flach = z.reshape(-1)
        puffer = np.empty(min(_STUECK, flach.size), dtype=np.uint64)
        for a in range(0, flach.size, _STUECK):
            x = flach[a:a + _STUECK]
            p = puffer[:x.size]
            np.right_shift(x, np.uint64(30), out=p)
            x ^= p
            x *= _A
            np.right_shift(x, np.uint64(27), out=p)
            x ^= p
            x *= _B
            np.right_shift(x, np.uint64(31), out=p)
            x ^= p
            x >>= np.uint64(11)
    return z * 2.0 ** -53


def argmax_los(werte, start, position: int) -> np.ndarray:
    """Index des größten Werts je Zeile; exakte Gleichstände werden durch Los entschieden (Positionen position*k .. position*k+k-1)."""
    werte = np.asarray(werte)
    gleich = werte == werte.max(axis=1, keepdims=True)
    wahl = np.argmax(gleich, axis=1)
    mehrfach = np.flatnonzero(gleich.sum(axis=1) > 1)
    if mehrfach.size:
        k = werte.shape[1]
        u = zahlen(np.asarray(start)[mehrfach], position * k, k)
        wahl[mehrfach] = np.argmax(np.where(gleich[mehrfach], u, -1.0), axis=1)
    return wahl
