"""Eine Zelle messen: eine Aufgabe, ein Verfahren, M Wiederholungen. Gemeinsam für das Tabellenwerkzeug, die App und die Tests."""

from dataclasses import dataclass

import numpy as np

import lfv_aufgaben as A
import lfv_core as K
import lfv_zellen as P
import lfv_vorrat as W

DELTA_SYN = A.ABSTAND      # PGS(0,5) in den synthetischen Aufgaben


@dataclass
class Aufgabe:
    quelle: object
    mu: np.ndarray            # wahre Erträge, (1, k) oder (Wiederholungen, k)
    sigma: np.ndarray | None
    k: int
    T: int
    delta: float
    lkw: bool


def aufbauen(zelle: str, M: int, seed: int, vorrat=None) -> Aufgabe:
    """Quelle und Wahrheit zu einem Zellennamen (siehe `lfv_zellen`)."""
    z = P.zerlege(zelle)
    if z["art"] == "veh":
        vorrat = vorrat if vorrat is not None else W.lade()
        return Aufgabe(vorrat.quelle(z["modus"], seed), vorrat.wahrheit_ertrag()[None, :], None, 15, 15 * z["tk"], P.DELTA_LKW, True)
    mu, sigma = A.aufgabe(z["lage"], z["k"], M, seed)
    return Aufgabe(A.FormQuelle(mu, sigma, seed, z["form"]), mu, sigma, z["k"], z["k"] * z["tk"], DELTA_SYN, False)


@dataclass
class Messung:
    richtig: np.ndarray      # (M,) bool: beste gewählt
    gut: np.ndarray          # (M,) bool: weniger als delta zurück
    verlust: np.ndarray      # (M,) Abstand zur besten (Opportunitätskosten)
    rueckfall: int
    gesucht: int


def rechne(zelle: str, schluessel: str, M: int, seed: int, vorrat=None) -> Messung:
    a = aufbauen(zelle, M, seed, vorrat)
    erg = K.lauf(K.Verfahren.aus(schluessel), a.quelle, M, a.k, a.T, seed=seed)
    if int(erg.n.sum(axis=1).max()) > a.T:
        raise AssertionError("Budget überschritten")
    richtig, gut, verlust = K.kennzahlen(a.mu, erg.wahl, a.delta)
    return Messung(richtig, gut, verlust, getattr(erg, "rueckfall", 0), getattr(erg, "entscheidungen", 0))


def zusammenfassen(m: Messung, referenz: Messung | None = None) -> dict:
    """Kennzahlen mit Standardfehlern; mit `referenz` (gleiche Läufe) zusätzlich die gepaarten Differenzen (diese minus Referenz)."""
    aus = {}
    for kurz, feld in (("pcs", m.richtig), ("pgs", m.gut), ("eoc", m.verlust)):
        aus[kurz], aus["se_" + kurz] = K.anteil_se(feld)
    if referenz is not None:
        aus["d_pcs"], aus["se_d_pcs"] = K.gepaart(m.richtig, referenz.richtig)
        aus["d_eoc"], aus["se_d_eoc"] = K.gepaart(m.verlust, referenz.verlust)
    if m.gesucht:
        aus["rueckfall_anteil"] = m.rueckfall / m.gesucht
    return aus
