"""Verfahren, Fassungen, Kennzahlen: die gemeinsame Oberfläche über den Regelmodulen.

Ein Verfahren ist ein Tripel (Regel, Fassung, n0) mit dem Textschlüssel "regel/fassung/n0", etwa "ocba/eigen/5" oder "halving/runde/0".
n0 ist die Zahl der Läufe je Variante vor dem Verteilen (bei „gleich“ und Halving je Runde: 0; bei Halving mit allen Läufen: Vorlauf, 0 = keiner)."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

import lfv_halving as H
import lfv_ocba as O
import lfv_regeln as G

REGELN = ("gleich", "ocba", "kg", "toptwo", "halving")
FASSUNGEN = {"gleich": ("-",), "ocba": ("eigen", "gepoolt"), "kg": G.KG_FASSUNGEN, "toptwo": G.TT_FASSUNGEN, "halving": ("runde", "alle")}


@dataclass(frozen=True)
class Verfahren:
    regel: str
    fassung: str = "-"
    n0: int = 0

    def __post_init__(self):
        if self.regel not in REGELN or self.fassung not in FASSUNGEN[self.regel]:
            raise ValueError(f"unbekanntes Verfahren {self.regel}/{self.fassung}")

    @property
    def schluessel(self) -> str:
        return f"{self.regel}/{self.fassung}/{self.n0}"

    @staticmethod
    def aus(schluessel: str) -> "Verfahren":
        regel, fassung, n0 = schluessel.split("/")
        return Verfahren(regel, fassung, int(n0))


def zulaessig(v: Verfahren, k: int, T: int) -> bool:
    """Ist das Verfahren mit diesem Budget definiert?"""
    if v.regel == "gleich":
        return T >= k
    if v.regel == "halving":
        if v.fassung == "runde":
            return v.n0 == 0 and T >= k * H.runden(k)
        return T >= k * max(v.n0, H.runden(k)) if v.n0 == 0 else v.n0 * k <= T
    if v.n0 < 2 or k * v.n0 > T:
        return False
    return not (v.regel == "kg" and v.fassung == "student" and v.n0 < 3)


def lauf(v: Verfahren, q, M: int, k: int, T: int, seed: int = 0, wdh0: int = 0, spur: bool = False):
    """Führt das Verfahren über M Wiederholungen aus. Ergebnis hat .wahl (M,), .n (M, k), .mittel (M, k), .spur."""
    if not zulaessig(v, k, T):
        raise ValueError(f"{v.schluessel} ist mit k = {k} und T = {T} nicht definiert")
    if v.regel == "gleich":
        erg = G.gleich_lauf(q, M, k, T, seed=seed, wdh0=wdh0)
        if spur:
            erg.spur = _gleich_spur(q, erg, wdh0)
        return erg
    if v.regel == "ocba":
        return O.ocba_lauf(q, M, k, T, n0=v.n0, delta=1, var=v.fassung, seed=seed, wdh0=wdh0, spur=spur)
    if v.regel == "halving":
        return H.halving_lauf(q, M, k, T, alle=v.fassung == "alle", n0=v.n0, seed=seed, wdh0=wdh0, spur=spur)
    return G.sequentiell_lauf(q, M, k, T, v.regel, v.fassung, v.n0, seed=seed, wdh0=wdh0, spur=spur)


def _gleich_spur(q, erg, wdh0: int):
    """Die Gleichverteilung Lauf für Lauf: reihum je ein Lauf an jede Variante, zuletzt der Rest."""
    import lfv_quellen as Q

    n = erg.n[0]
    k = n.size
    folge = [i for r in range(int(n.max())) for i in range(k) if n[i] > r]
    stand = np.zeros(k, dtype=np.int64)
    summe = np.zeros(k)
    schritte = []
    x_alle = [Q.werte(q, wdh0, i, np.arange(n[i])) for i in range(k)]
    for t, i in enumerate(folge):
        schritte.append({"t": t, "n": stand.copy(), "mittel": np.where(stand > 0, summe / np.maximum(stand, 1), np.nan), "zu": np.eye(k, dtype=np.int64)[i]})
        summe[i] += x_alle[i][stand[i]]
        stand[i] += 1
    return schritte


# --- Kennzahlen ---------------------------------------------------------------------------------------------------------------------------

def gute_menge(mu, delta: float) -> np.ndarray:
    """Varianten, die weniger als delta hinter der besten liegen (letzte Achse = Varianten)."""
    mu = np.asarray(mu, dtype=np.float64)
    return mu > mu.max(axis=-1, keepdims=True) - delta + 1e-9


def kennzahlen(mu, wahl, delta: float = 0.5, wdh0: int = 0):
    """Je Wiederholung (richtig, gut, verlust): beste gewählt (PCS), weniger als delta zurück (PGS), Abstand zur besten (Opportunitätskosten).
    mu hat die Form (1, k), (k,) oder (Wiederholungen, k) und wird dann mit wdh0 + m indiziert."""
    mu = np.atleast_2d(np.asarray(mu, dtype=np.float64))
    wahl = np.asarray(wahl)
    zeilen = np.zeros(wahl.size, dtype=np.int64) if mu.shape[0] == 1 else wdh0 + np.arange(wahl.size)
    m = mu[zeilen]
    beste = m.max(axis=1)
    gewaehlt = m[np.arange(wahl.size), wahl]
    return gewaehlt >= beste - 1e-12, gute_menge(m, delta)[np.arange(wahl.size), wahl], beste - gewaehlt


def anteil_se(x) -> tuple:
    """Mittel und Standardfehler des Mittels."""
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else 0.0


def gepaart(x, y) -> tuple:
    """Mittel von x - y und sein Standardfehler (gepaarte Wiederholungen)."""
    return anteil_se(np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64))


def pcs_gleich_exakt(mu, sigma, n: int, punkte: int = 4001) -> float:
    """PCS der Gleichverteilung mit n Läufen je Variante bei normalen Läufen, aus der Definition: P(Mittel der besten ist größer als jedes andere)
    = Integral über φ(z) · Produkt Φ((mu_b + sigma_b z/√n - mu_i)·√n/sigma_i). Verlangt eine eindeutig beste Variante."""
    mu = np.asarray(mu, dtype=np.float64).ravel()
    sigma = np.broadcast_to(np.asarray(sigma, dtype=np.float64).ravel(), mu.shape)
    b = int(np.argmax(mu))
    if np.sum(mu >= mu[b] - 1e-12) != 1:
        raise ValueError("die beste Variante muss eindeutig sein")
    z = np.linspace(-9.0, 9.0, punkte)
    w = np.exp(-0.5 * z * z)
    w /= w.sum()
    x = mu[b] + sigma[b] / np.sqrt(n) * z
    rest = np.delete(np.arange(mu.size), b)
    prod = np.prod(ndtr((x[:, None] - mu[rest]) * np.sqrt(n) / sigma[rest]), axis=1)
    return float(np.sum(w * prod))
