"""Aufgaben: synthetische Lagen mit bekannter Wahrheit und die Quellen dazu (Erträge, größer ist besser).

Lagen (k Varianten, ein Lauf hat die Streuung sigma):
* „unguenstig“: eine Variante liegt 0,5 vorn, alle anderen gleich; sigma = 1 (ungünstigste Lage).
* „treppe“: Mittel 0, -0,2, -0,4, ...; sigma = 1.
* „gestreut“: Mittel zufällig aus N(0; 0,5²), je Wiederholung neu; sigma = 1.
* „ungleich“: wie gestreut, dazu sigma je Variante zufällig zwischen 0,5 und 2 (gleichverteilt im Logarithmus).
* „laut“ / „leise“: die ungünstigsten Mittel; die beste streut mit 2 und die anderen mit 0,5 (laut) bzw. umgekehrt (leise).
Rauschform: normal oder (jeweils auf Mittel 0 und Streuung 1 gebracht) rechtsschief („exp+“, Schiefe +2), linksschief („exp-“, -2), lognormal („logn+“, +6,2)."""

import math

import numpy as np

import lfv_rng as R

ABSTAND = 0.5
LAGEN = ("unguenstig", "treppe", "gestreut", "ungleich", "laut", "leise")
FORMEN = ("normal", "exp+", "exp-", "logn+")
ZWECK_NORMAL = 1        # dieselbe Nummer wie die Normalquelle
ZWECK_LAGE = 21
ZWECK_SIGMA = 22


def aufgabe(lage: str, k: int, M: int, seed: int, wdh0: int = 0):
    """(mu, sigma) der Lage. mu hat die Form (1, k) oder, bei zufälligen Mitteln, (wdh0 + M, k) und wird mit der Wiederholung indiziert; sigma ebenso."""
    if lage not in LAGEN or k < 2:
        raise ValueError("unbekannte Lage oder k < 2")
    sigma = np.ones((1, k))
    if lage in ("unguenstig", "laut", "leise"):
        mu = np.zeros((1, k))
        mu[0, 0] = ABSTAND
        if lage != "unguenstig":
            beste, rest = (2.0, 0.5) if lage == "laut" else (0.5, 2.0)
            sigma = np.full((1, k), rest)
            sigma[0, 0] = beste
    elif lage == "treppe":
        mu = (-0.2 * np.arange(k, dtype=np.float64))[None, :]
    else:
        wdh = np.arange(wdh0 + M)[:, None]
        var = np.arange(k)[None, :]
        mu = ABSTAND * R.normal_bei(R.strom_start(seed, ZWECK_LAGE, wdh, var), np.zeros(1, dtype=np.int64))
        if lage == "ungleich":
            u = R.uniform_bei(R.strom_start(seed, ZWECK_SIGMA, wdh, var), np.zeros(1, dtype=np.int64))
            sigma = np.exp(math.log(0.5) + math.log(4.0) * u)
    return mu, sigma


def form_werte(start, j, form: str) -> np.ndarray:
    """Beobachtungen j mit Mittel 0 und Streuung 1 in der gewünschten Form."""
    if form == "normal":
        return R.normal_bei(start, j)
    if form in ("exp+", "exp-"):
        w = 1.0 - R.uniform_bei(start, j)           # in (0, 1]
        e = -np.log(w) - 1.0
        return e if form == "exp+" else -e
    if form == "logn+":
        x = np.exp(R.normal_bei(start, j))
        return (x - math.exp(0.5)) / math.sqrt((math.e - 1.0) * math.e)
    raise ValueError("unbekannte Rauschform")


class FormQuelle:
    """Unabhängige Beobachtungen mu + sigma · Rauschen. mu und sigma haben die Form (1, k) oder (Wiederholungen, k).
    Bei normaler Form liefert sie dieselben Zahlen wie `lfv_quellen.NormalQuelle` mit gleichem Zufalls-Seed."""

    def __init__(self, mu, sigma, seed: int, form: str = "normal", zweck: int = ZWECK_NORMAL):
        self.mu = np.atleast_2d(np.asarray(mu, dtype=np.float64))
        self.sigma = np.atleast_2d(np.asarray(sigma, dtype=np.float64))
        self.k = self.mu.shape[1]
        self.sigma = np.broadcast_to(self.sigma, (self.sigma.shape[0], self.k))
        self.seed, self.form, self.zweck = int(seed), form, int(zweck)

    def starts(self, wdh, var):
        return R.strom_start(self.seed, self.zweck, wdh, var)

    def aus_start(self, start, var, j, wdh=None):
        var = np.asarray(var)
        mu = self.mu[0][var] if self.mu.shape[0] == 1 else self.mu[np.asarray(wdh), var]
        sg = self.sigma[0][var] if self.sigma.shape[0] == 1 else self.sigma[np.asarray(wdh), var]
        return mu + sg * form_werte(start, j, self.form)
