"""Rechnungen der App und alle Verdikte (reine Funktionen: gerechnete Werte hinein, (Art, Satz) heraus).

Art ist der Name der Streamlit-Meldung: "success", "info" oder "warning". Die App ruft `getattr(st, Art)(Satz)`."""

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import lfv_aufgaben as A
import lfv_constants as C
import lfv_core as K
import lfv_zellen as P
import lfv_vorrat as W
from lfv_format import aufzaehlung, ganz, vorzeichen, zahl

TABELLEN = Path(__file__).resolve().parent / "data" / "lfv_tabellen.json"


@lru_cache(maxsize=1)
def tabellen() -> dict:
    return json.loads(TABELLEN.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def vorrat() -> W.Vorrat:
    return W.lade()


# --- Einstellungen ---------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Settings:
    lage: str = C.DEFAULT_LAGE
    k: int = C.DEFAULT_K
    je: int = C.DEFAULT_JE
    verfahren: str = C.DEFAULT_VERFAHREN
    n0: int = C.DEFAULT_N0
    seed: int = C.DEFAULT_SEED

    @property
    def lkw(self) -> bool:
        return self.lage.startswith("lkw")


def effektives_verfahren(verfahren: str, n0: int, je: int):
    """(Verfahren, Hinweise): bringt n0 in den Bereich, in dem das Verfahren mit diesem Budget definiert ist, und sagt, was geändert wurde."""
    if verfahren == "gleich":
        return K.Verfahren("gleich", "-", 0), []
    regel, fassung = verfahren.split("/")
    if regel == "halving":
        return K.Verfahren(regel, fassung, 0), []
    hinweise = []
    n = n0
    if regel == "kg" and fassung == "student" and n < 3:
        n = 3
        hinweise.append("Knowledge Gradient in der Student-Fassung braucht mindestens 3 Läufe je Variante; gerechnet wird mit n0 = 3.")
    if n > je:
        n = je
        hinweise.append(f"n0 kann nicht größer sein als die Läufe je Variante; gerechnet wird mit n0 = {n}.")
    if n == je:
        hinweise.append("Mit n0 gleich den Läufen je Variante ist das ganze Budget schon im Anlauf verbraucht: Es wird nichts nach Zwischenstand verteilt.")
    return K.Verfahren(regel, fassung, n), hinweise


# --- ein Lauf (Primäransicht) ------------------------------------------------------------------------------------------------------------------

@dataclass
class Lauf:
    namen: list
    wahr: np.ndarray           # wahre Erträge
    lkw: bool
    k: int
    T: int
    verfahren: K.Verfahren
    ergebnis: object
    spur: list
    hinweise: list

    @property
    def wahl(self) -> int:
        return int(self.ergebnis.wahl[0])

    @property
    def beste(self) -> int:
        return int(np.argmax(self.wahr))

    @property
    def abstand(self) -> float:
        return float(self.wahr.max() - self.wahr[self.wahl])

    def anzeige(self, ertrag):
        """Erträge in der Anzeigerichtung: an der Lkw-Abfertigung Kosten (minus Ertrag)."""
        return -np.asarray(ertrag) if self.lkw else np.asarray(ertrag)


def ein_lauf(s: Settings) -> Lauf:
    v, hinweise = effektives_verfahren(s.verfahren, s.n0, s.je)
    if s.lkw:
        vor = vorrat()
        quelle = vor.quelle("gemeinsam" if s.lage == "lkw_crn" else "unabhaengig", s.seed)
        wahr = vor.wahrheit_ertrag()
        namen = W.namen()
        k = W.K_LKW
    else:
        k = s.k
        mu, sigma = A.aufgabe(s.lage, k, 1, s.seed)
        quelle = A.FormQuelle(mu, sigma, s.seed)
        wahr = mu[0]
        namen = [f"V{i + 1}" for i in range(k)]
    erg = K.lauf(v, quelle, 1, k, k * s.je, seed=s.seed, spur=True)
    return Lauf(namen, np.asarray(wahr), s.lkw, k, k * s.je, v, erg, erg.spur, hinweise)


def pruefe_ergebnis(erg, k: int, T: int, verfahren: K.Verfahren) -> list:
    """Unabhängige Prüfung des Ergebnisses eines Laufs; gibt die verletzten Regeln zurück."""
    fehler = []
    n = erg.n
    if n.shape[1] != k or (n < 0).any():
        fehler.append("Läufe je Variante nicht plausibel")
    gesamt = n.sum(axis=1)
    if verfahren.regel == "halving":
        if (gesamt > T).any() or (gesamt <= T - k).any():
            fehler.append("Sequential Halving hält das Budget nicht ein")
    elif (gesamt != T).any():
        fehler.append("das Budget wird nicht genau verbraucht")
    if verfahren.regel in ("ocba", "kg", "toptwo") and (n < verfahren.n0).any():
        fehler.append("eine Variante hat weniger als n0 Läufe")
    if verfahren.regel != "halving":
        zeile = np.arange(n.shape[0])
        if (erg.mittel[zeile, erg.wahl] < erg.mittel.max(axis=1) - 1e-12).any():
            fehler.append("gewählt ist nicht die Variante mit dem größten Mittel")
    return fehler


def schritt_text(lauf: Lauf, i: int) -> str:
    """Begründung des nächsten Laufs im Schritt i der Spur (sequentielle Verfahren und Gleichverteilung)."""
    s = lauf.spur[i]
    ziel = int(np.argmax(s["zu"]))
    name = lauf.namen[ziel]
    t = int(s["t"])
    kopf = f"Lauf {t + 1} geht an **{name}**. "
    regel = lauf.verfahren.regel
    if regel == "gleich":
        return kopf + "Gleichverteilung: reihum, ohne auf die Zwischenstände zu schauen."
    if regel == "ocba":
        soll = s["anteile"][ziel] * (t + 1)
        return kopf + (f"Soll nach {t + 1} Läufen: {zahl(soll)} für {name}, bisher {int(s['n'][ziel])}; das ist die größte Fehlmenge "
                       f"(+{zahl(s['fehlmenge'][ziel])}). Als Beste gilt gerade {lauf.namen[s['beste']]}.")
    if regel == "kg":
        wert = math.exp(float(s["kg_logwert"][ziel]))
        return kopf + f"Dort ist der KG-Wert (erwarteter Zuwachs durch genau einen weiteren Lauf) am größten: {wert_text(wert)}."
    erste = lauf.namen[s["erste"]]
    if s["zweiter_gesucht"]:
        return kopf + f"Der erste Zug aus der Posterior lag bei {erste}. Die Münze verlangt einen Herausforderer: {name}."
    return kopf + f"Der erste Zug aus der Posterior lag bei {erste}. Die Münze gibt diesem den Lauf."


def wert_text(x: float) -> str:
    if x >= 0.001:
        return zahl(x, 4)
    if x <= 0:
        return "praktisch 0"
    e = int(math.floor(math.log10(x)))
    return f"{zahl(x / 10 ** e, 1)} · 10^{e}"


def letzter_lauf(lauf: Lauf, variante: int):
    """Nummer (ab 1) des letzten Laufs, den die Variante nach dem Anlauf bekam; None, wenn keiner nach dem Anlauf."""
    for s in reversed(lauf.spur):
        if s["zu"][variante]:
            return int(s["t"]) + 1
    return None


def anlauf_beobachtung(lauf: Lauf) -> str:
    """Nur Beobachtung an dieser einen Auswahl: seit wann die wirklich beste Variante nichts mehr bekam."""
    b = lauf.beste
    name = lauf.namen[b]
    ohne = sum(1 for i in range(lauf.k) if letzter_lauf(lauf, i) is None)
    t = letzter_lauf(lauf, b)
    if t is None:
        satz = f"Die wirklich beste Variante {name} hat nach dem Anlauf keinen Lauf mehr bekommen."
    elif t < lauf.T:
        satz = f"Die wirklich beste Variante {name} hat seit Lauf {t} von {lauf.T} keinen Lauf mehr bekommen."
    else:
        satz = f"Die wirklich beste Variante {name} bekam auch den letzten Lauf."
    return satz + f" Nach dem Anlauf gar keinen Lauf mehr bekamen {ohne} von {lauf.k} Varianten. Das ist eine Beobachtung an dieser einen Auswahl, kein Urteil."


def verdict_lauf(name: str, ist_beste: bool, abstand: float, lkw: bool, beste_name: str):
    if ist_beste:
        return "success", f"In dieser einen Auswahl wird **{name}** gewählt, die wirklich beste Variante. Eine Auswahl sagt nichts über die Trefferquote."
    einheit = "Kosteneinheiten je Schicht" if lkw else "(wahrer Abstand)"
    return "info", (f"In dieser einen Auswahl wird **{name}** gewählt; die wirklich beste ist {beste_name}, **{zahl(abstand)}** {einheit} besser. "
                    "Eine Auswahl sagt nichts über die Trefferquote.")


# --- Zählung über die Aufgaben ------------------------------------------------------------------------------------------------------------------

def lage_gegen_gleich(d: float, se: float, schwelle: float = 0.0) -> str:
    """Die eine Regel für alle Sätze über den Vergleich mit der Gleichverteilung (gepaarte Differenz d, größer ist besser, Standardfehler se):
    „gleich“: höchstens 2 Standardfehler; sonst „vorn“ bzw. „hinten“, wenn |d| mindestens `schwelle` ist, und „knapp_vorn“ bzw. „knapp_hinten“, wenn der
    Unterschied mehr als 2 Standardfehler beträgt, aber kleiner als die Schwelle ist."""
    if abs(d) <= 2 * se:
        return "gleich"
    if d > 0:
        return "vorn" if d >= schwelle else "knapp_vorn"
    return "hinten" if -d >= schwelle else "knapp_hinten"


def kategorie(d: float, se: float, schwelle: float = 0.0) -> str:
    """„vorn“, „hinten“ oder „offen“ für die Zählung; „offen“ ist alles Übrige (nicht zu unterscheiden oder kleiner als die Schwelle)."""
    lage = lage_gegen_gleich(d, se, schwelle)
    return lage if lage in ("vorn", "hinten") else "offen"


def zellen_lage(zelle: str, eintrag: dict, schwelle: float = P.SCHWELLE_PCS) -> str:
    """`lage_gegen_gleich` einer Zelle: synthetisch nach PCS mit `schwelle`, an der Lkw-Abfertigung nach Opportunitätskosten ohne Schwelle."""
    if P.zerlege(zelle)["art"] == "veh":
        return lage_gegen_gleich(-eintrag["d_eoc"], eintrag["se_d_eoc"])
    return lage_gegen_gleich(eintrag["d_pcs"], eintrag["se_d_pcs"], schwelle)


def zellen_kategorie(zelle: str, eintrag: dict, schwelle: float = P.SCHWELLE_PCS) -> str:
    """Synthetisch nach PCS (mehr als 2 SE und mindestens `schwelle`), an der Lkw-Abfertigung nach Opportunitätskosten (mehr als 2 SE)."""
    lage = zellen_lage(zelle, eintrag, schwelle)
    return lage if lage in ("vorn", "hinten") else "offen"


def zaehle(tab: dict, schluessel: str, aufgaben=P.AUFGABEN, schwelle: float = P.SCHWELLE_PCS) -> dict:
    """Zählt vorn / hinten / offen gegen die Gleichverteilung; „offen“ zusätzlich getrennt nach gleich (höchstens 2 SE), knapp_vorn und knapp_hinten
    (mehr als 2 SE, aber kleiner als die Schwelle). Nicht gemessene Aufgaben stehen unter „fehlt“."""
    aus = {name: [] for name in ("vorn", "hinten", "offen", "fehlt", "gleich", "knapp_vorn", "knapp_hinten")}
    for z in aufgaben:
        e = tab["zellen"][z]["methoden"].get(schluessel)
        if e is None:
            aus["fehlt"].append(z)
            continue
        lage = zellen_lage(z, e, schwelle)
        aus[lage].append(z)
        if lage not in ("vorn", "hinten"):
            aus["offen"].append(z)
    return aus


def zellen_name(zelle: str) -> str:
    z = P.zerlege(zelle)
    if z["art"] == "veh":
        return f"Lkw-Abfertigung, {z['tk']} je Variante, " + ("unabhängig" if z["modus"] == "unabhaengig" else "gemeinsame Zufallszahlen")
    lagen = {"unguenstig": "beste knapp vorn", "treppe": "Treppe", "gestreut": "gestreut", "ungleich": "gestreut, Streuungen zufällig ungleich",
             "laut": "beste laut", "leise": "beste leise"}
    formen = {"normal": "", "exp+": ", rechtsschief", "exp-": ", linksschief", "logn+": ", lognormal"}
    return f"k = {z['k']}, {z['tk']} je Variante, {lagen[z['lage']]}{formen[z['form']]}"


def verdict_kern(name: str, zaehlung: dict, ist_gleich: bool = False):
    if ist_gleich:
        return "info", "Die Gleichverteilung ist selbst die Vergleichsgröße. Wählen Sie links ein Verfahren, das nach Zwischenstand verteilt."
    v, h, o = (len(zaehlung[x]) for x in ("vorn", "hinten", "offen"))
    n = v + h + o
    if n == 0:
        return "info", f"{name} ist nicht in der Übersicht über alle Aufgaben gemessen."
    satz = (f"**{name}** lag in {v} von {n} gemessenen Aufgaben vor der Gleichverteilung und in {h} dahinter "
            f"(synthetisch: gepaart mehr als 2 Standardfehler und mindestens 0,005 in der Trefferquote; Lkw-Abfertigung: mehr als 2 Standardfehler in den "
            "Opportunitätskosten).")
    if o:
        satz += (f" Nach dieser Zählweise offen: {o}. Davon höchstens 2 Standardfehler Unterschied: {len(zaehlung['gleich'])}; mehr als 2 Standardfehler, "
                 f"aber weniger als 0,005: {len(zaehlung['knapp_vorn'])} davor, {len(zaehlung['knapp_hinten'])} dahinter.")
    satz += " Das ist eine Zählung über diese Aufgaben, keine Zusage."
    if h == 0 and v > 0:
        return "success", satz
    if h > 0 and h >= v:
        return "warning", satz
    return "info", satz


# --- Worte zum Vergleich mit der Gleichverteilung -----------------------------------------------------------------------------------------------

_KNAPP = "(mehr als 2 Standardfehler, aber weniger als 0,005)"
WORTE_GEGEN_GLEICH = {
    "vorn": "über gleich verteilt",
    "knapp_vorn": f"knapp über gleich verteilt {_KNAPP}",
    "gleich": "nicht von gleich verteilt zu unterscheiden (höchstens 2 Standardfehler)",
    "knapp_hinten": f"knapp unter gleich verteilt {_KNAPP}",
    "hinten": "unter gleich verteilt",
}


def vorgerechnet_satz(name: str, lage: str) -> str:
    """Satzkern „liegt/ist {name} …“ zu einer Lage aus `lage_gegen_gleich`."""
    verb = "ist" if lage == "gleich" else "liegt"
    return f"{verb} {name} {WORTE_GEGEN_GLEICH[lage]}"


# --- Experiment 1: live ------------------------------------------------------------------------------------------------------------------------

def e1_rechnen(lage: str, k: int, je: int, verfahren: str, seed: int, M: int = C.E1_M) -> dict:
    """M Auswahlen mit dem Verfahren (n0 = 5, wo es eines hat) und gleich verteilt auf denselben Läufen."""
    v, hinweise = effektives_verfahren(verfahren, 5, je)
    mu, sigma = A.aufgabe(lage, k, M, seed)
    q = A.FormQuelle(mu, sigma, seed)
    aus = {"verfahren": v, "hinweise": hinweise, "M": M, "k": k}
    rang = np.argsort(-np.broadcast_to(mu, (M, k)), axis=1, kind="stable")
    paare = []
    for key, verf in (("x", v), ("g", K.Verfahren("gleich", "-", 0))):
        erg = K.lauf(verf, q, M, k, k * je, seed=seed)
        richtig, _, verlust = K.kennzahlen(mu, erg.wahl)
        paare.append((richtig, verlust))
        aus["pcs_" + key], aus["se_" + key] = K.anteil_se(richtig)
        aus["eoc_" + key] = float(verlust.mean())
        aus["laeufe_" + key] = np.take_along_axis(erg.n, rang, axis=1).mean(axis=0)
    aus["d"], aus["se_d"] = K.gepaart(paare[0][0], paare[1][0])
    return aus


def e1_gefroren(tab: dict, lage: str, k: int, je: int, schluessel: str):
    """Die vorgerechnete Zelle mit 10 000 Wiederholungen, falls es sie gibt."""
    zelle = P.syn(k, je, lage)
    e = tab["zellen"].get(zelle, {}).get("methoden", {})
    if schluessel in e and P.GLEICH in e:
        return {"M": tab["zellen"][zelle]["M"], "x": e[schluessel], "g": e[P.GLEICH]}
    return None


def verdict_e1(name: str, M: int, pcs_x: float, pcs_g: float, d: float, se: float, ist_gleich: bool = False, ohne_verteilen: bool = False,
               gefroren: dict | None = None):
    kopf = (f"In {M} Wiederholungen traf {name} in {zahl(100 * pcs_x, 1)} %, gleich verteilt in {zahl(100 * pcs_g, 1)} % "
            f"(gepaart {vorzeichen(100 * d, 1)} ± {zahl(100 * se, 1)} Punkte).")
    if ist_gleich:
        return "info", f"Gleich verteilt ist selbst die Vergleichsgröße ({zahl(100 * pcs_g, 1)} % in {M} Wiederholungen)."
    if ohne_verteilen:
        return "info", kopf + " Mit dieser Einstellung wird nichts nach Zwischenstand verteilt; ein Unterschied zur Gleichverteilung ist kein Ergebnis des Verfahrens."
    if abs(d) <= 2 * se:
        art, satz = "info", " **Hier ist in dieser Stichprobe kein Unterschied zu sehen** (höchstens 2 Standardfehler)."
    else:
        art, satz = "info", " In dieser Stichprobe ist der Unterschied größer als 2 Standardfehler; ein Rangurteil gibt eine Stichprobe dieser Größe nicht."
    if gefroren is not None:
        gx = gefroren["x"]
        lage = lage_gegen_gleich(gx["d_pcs"], gx["se_d_pcs"], P.SCHWELLE_PCS)
        satz += (f" Vorgerechnet mit {ganz(gefroren['M'])} Wiederholungen {vorgerechnet_satz(name, lage)}: "
                 f"{zahl(gx['pcs'], 3)} gegen {zahl(gefroren['g']['pcs'], 3)}.")
        art = {"vorn": "success", "hinten": "warning"}.get(lage, "info")
    return art, kopf + satz


# --- Experiment 2: der Anlauf ---------------------------------------------------------------------------------------------------------------------

def e2_schluessel(fassung: str, n0: int):
    """Schlüssel der vorgerechneten Zelle zu Fassung und n0; None, wenn die Fassung mit n0 nicht definiert ist."""
    if fassung == "kg/student" and n0 < 3:
        return None
    return f"{fassung}/{n0}"


def e2_kurve(tab: dict, lage: str, fassung: str):
    """[(n0, Eintrag)] für alle n0 des Rasters, für die es die Zelle gibt, und der Eintrag der Gleichverteilung."""
    e = tab["zellen"][P.syn(10, 30, lage)]["methoden"]
    reihe = []
    for n0 in C.N0_WERTE:
        s = e2_schluessel(fassung, n0)
        if s is not None and s in e:
            reihe.append((n0, e[s]))
    return reihe, e[P.GLEICH]


def verdict_e2(name: str, n0: int, eintrag: dict | None, gleich: dict, spanne=None):
    if eintrag is None:
        return "info", f"{name} ist mit n0 = {n0} nicht definiert (die Student-Fassung braucht mindestens 3 Läufe je Variante)."
    lage = lage_gegen_gleich(eintrag["d_pcs"], eintrag["se_d_pcs"], P.SCHWELLE_PCS)
    u, g = zahl(eintrag["pcs"], 3), zahl(gleich["pcs"], 3)
    if lage == "hinten":
        art, satz = "warning", f"Hier verteilt **{name}** mit n0 = {n0} schlechter als gleich verteilt: {u} gegen {g}."
    elif lage == "vorn":
        art, satz = "success", f"Hier liegt **{name}** mit n0 = {n0} über gleich verteilt: {u} gegen {g}."
    elif lage == "gleich":
        art, satz = "info", (f"Hier ist zwischen **{name}** mit n0 = {n0} und gleich verteilt kein Unterschied zu sehen (höchstens 2 Standardfehler; "
                             f"{u} gegen {g}).")
    else:
        art, satz = "info", f"Hier liegt **{name}** mit n0 = {n0} {WORTE_GEGEN_GLEICH[lage]}: {u} gegen {g}."
    if spanne is not None:
        satz += f" Über das ganze n0-Raster liegt die Trefferquote dieser Fassung zwischen {zahl(spanne[0], 3)} und {zahl(spanne[1], 3)}."
    return art, satz


def verdict_e2_uebersicht(name: str, n0: int, hinten: int, gesamt: int):
    if hinten == 0:
        return "info", (f"In diesen Messungen lag {name} mit n0 = {n0} in keiner der {gesamt} Aufgaben um mehr als 2 Standardfehler und mindestens 0,005 in der "
                        "Trefferquote hinter gleich verteilt.")
    wort = "Aufgabe" if hinten == 1 else "Aufgaben"
    return "warning", (f"In diesen Messungen lag {name} mit n0 = {n0} in {hinten} von {gesamt} {wort} um mehr als 2 Standardfehler und mindestens 0,005 in der "
                       "Trefferquote hinter gleich verteilt.")


# --- Experiment 3: mehr Budget -----------------------------------------------------------------------------------------------------------------

def e3_zeilen(tab: dict, lage: str, schluessel: str):
    """[(je Variante, Eintrag, Eintrag Gleichverteilung)] über das Budgetraster (nur gemessene Zellen)."""
    aus = []
    for tk in P.BUDGET_RASTER:
        e = tab["zellen"][P.syn(10, tk, lage)]["methoden"]
        if schluessel in e:
            aus.append((tk, e[schluessel], e[P.GLEICH]))
    return aus


def e3_rand(tab: dict):
    """Abgestimmtes n0 bei 100 Läufen je Variante für k = 5 und 20 (ungünstigste Lage): [(k, n0, Eintrag, Eintrag Gleichverteilung)]."""
    aus = []
    for zelle in P.RAND_ZELLEN:
        n0 = tab["rand_n0"][zelle]
        e = tab["zellen"][zelle]["methoden"]
        aus.append((P.zerlege(zelle)["k"], n0, e[f"ocba/eigen/{n0}"], e[P.GLEICH]))
    return aus


def verdict_e3(name: str, n0: int, lage: str, zeilen: list, rand: list | None = None):
    """zeilen: [(je, Eintrag, Gleich-Eintrag)]; die Wörter folgen aus den gemessenen gepaarten Differenzen."""
    gruppen = {kat: [] for kat in WORTE_GEGEN_GLEICH}
    for tk, x, g in zeilen:
        gruppen[lage_gegen_gleich(x["d_pcs"], x["se_d_pcs"], P.SCHWELLE_PCS)].append(tk)
    lagename = C.E1_LAGE_NAMEN[lage]
    kopf = f"{name} mit n0 = {n0}, {lagename}: "
    n = len(zeilen)
    teile = []
    for kat, wort in WORTE_GEGEN_GLEICH.items():
        if not gruppen[kat]:
            continue
        if len(gruppen[kat]) == n:
            teile.append(f"auf allen {n} Budgets {wort}")
        else:
            teile.append(f"bei {aufzaehlung(str(t) for t in gruppen[kat])} Läufen je Variante {wort}")
    tk, x, g = zeilen[-1]
    satz = kopf + "; ".join(teile) + f". Bei {tk} je Variante: {zahl(x['pcs'], 3)} gegen {zahl(g['pcs'], 3)}."
    if gruppen["hinten"]:
        art = "warning"
    elif len(gruppen["vorn"]) == n:
        art = "success"
    else:
        art = "info"
    if rand:
        stuecke = []
        for k, rn0, ex, eg in rand:
            wort = WORTE_GEGEN_GLEICH[lage_gegen_gleich(ex["d_pcs"], ex["se_d_pcs"], P.SCHWELLE_PCS)]
            stuecke.append(f"k = {k} mit n0 = {rn0}: {zahl(ex['pcs'], 3)} gegen {zahl(eg['pcs'], 3)}, {wort}")
        satz += (" Mit abgestimmtem n0 bei 100 Läufen je Variante (gleiche Lage, eigene Varianz): " + "; ".join(stuecke)
                 + ". Für diese Kurve (k = 10) ist ein abgestimmtes n0 nicht gemessen.")
    return art, satz


# --- Experimente 4 und 5: Gruppen mit gepaarten Vergleichen ------------------------------------------------------------------------------------

def paar(tab: dict, zelle: str, a: str, b: str, mass: str = "pcs"):
    """Gepaarte Differenz (a minus b) und Standardfehler aus der Tabelle; a == b ergibt (0, 0)."""
    if a == b:
        return 0.0, 0.0
    p = tab["paare"][zelle]
    if f"{a}|{b}" in p:
        e, vz = p[f"{a}|{b}"], 1.0
    else:
        e, vz = p[f"{b}|{a}"], -1.0
    return vz * e["d_" + mass], e["se_d_" + mass]


def gruppe(tab: dict, zelle: str, einstellung: str) -> list:
    """Verfahrensschlüssel einer Gruppe: gleich verteilt und je Verfahren die Voreinstellung oder die auf dem Abstimm-Seed gewählte Fassung."""
    if einstellung == "standard":
        return [P.GLEICH, *P.VOREINSTELLUNGEN]
    wahl = tab["abgestimmt"][zelle]
    return [P.GLEICH, *(wahl[f] for f in P.FAMILIEN)]


def anzeige_name(schluessel: str, zelle: str) -> str:
    name = P.name(schluessel, kurz=True)
    if P.gepoolt(schluessel) and not P.annahme_gleiche_streuung_gilt(zelle):
        name += " [Annahme gleicher Streuungen, hier falsch]"
    return name


def spitze(tab: dict, zelle: str, schluessel: list, mass: str, groesser_besser: bool):
    """(Reihenfolge, Spitzenliste): beste zuerst; in der Spitzenliste stehen die erste und alle, die höchstens 2 gepaarte Standardfehler hinter ihr liegen.
    Steht die erste allein darin, führt sie (mehr als 2 Standardfehler vor jeder anderen)."""
    e = tab["zellen"][zelle]["methoden"]
    reihe = sorted(schluessel, key=lambda v: e[v][mass], reverse=groesser_besser)
    erste = reihe[0]
    gleichauf = [erste]
    for v in reihe[1:]:
        d, se = paar(tab, zelle, erste, v, mass)
        vorsprung = d if groesser_besser else -d
        if vorsprung <= 2 * se:
            gleichauf.append(v)
    return reihe, gleichauf


def verdict_e4(spitzen_namen: list, unter_namen: list, gruppen_name: str = "abgestimmt", knapp_namen=()):
    """spitzen_namen: Namen der Spitze (ein Name = führt, mehrere = gleichauf); unter_namen: Standardfassungen unter gleich verteilt; knapp_namen:
    Standardfassungen knapp darunter (mehr als 2 Standardfehler, aber weniger als die Schwelle)."""
    if len(spitzen_namen) == 1:
        eins = f"Unter den Fassungen ({gruppen_name}) führt hier **{spitzen_namen[0]}**."
    else:
        eins = f"Unter den Fassungen ({gruppen_name}) liegen hier {aufzaehlung(spitzen_namen)} gleichauf (höchstens 2 Standardfehler hinter der Spitze)."
    drei = f" Knapp unter gleich verteilt {_KNAPP}: {aufzaehlung(knapp_namen)}." if knapp_namen else ""
    if unter_namen:
        zwei = f"Mit der Standardfassung {'liegt' if len(unter_namen) == 1 else 'liegen'} {aufzaehlung(unter_namen)} unter gleich verteilt."
        return "warning", eins + " " + zwei + drei
    return "info", eins + " Keine Standardfassung liegt hier um mehr als 2 Standardfehler und mindestens 0,005 unter gleich verteilt." + drei


def e4_auswertung(tab: dict, zelle: str, einstellung: str = "abgestimmt"):
    _, oben = spitze(tab, zelle, gruppe(tab, zelle, einstellung), "pcs", True)
    e = tab["zellen"][zelle]["methoden"]
    unter = [P.name(v, kurz=True) for v in P.VOREINSTELLUNGEN if zellen_lage(zelle, e[v]) == "hinten"]
    knapp = [P.name(v, kurz=True) for v in P.VOREINSTELLUNGEN if zellen_lage(zelle, e[v]) == "knapp_hinten"]
    return [anzeige_name(v, zelle) for v in oben], unter, knapp


def verdict_e5(je: int, einstellung: str, spitzen_namen: list, schlechter: list, nicht_unterschieden: list):
    kopf = f"Einstellung {C.EINSTELLUNG_NAMEN[einstellung]}, {je} Läufe je Verteilung: "
    if len(spitzen_namen) == 1:
        eins = f"**{spitzen_namen[0]}** hat die kleinsten Opportunitätskosten."
    else:
        eins = f"{aufzaehlung(spitzen_namen)} liegen gleichauf (höchstens 2 Standardfehler über den kleinsten Opportunitätskosten)."
    zwei = (f" Schlechter als gleich verteilt: {aufzaehlung(schlechter) or 'keines'}; "
            f"nicht unterschieden (höchstens 2 Standardfehler): {aufzaehlung(nicht_unterschieden) or 'keines'}.")
    return ("warning" if schlechter else "info"), kopf + eins + zwei


def e5_auswertung(tab: dict, zelle: str, einstellung: str):
    schluessel = gruppe(tab, zelle, einstellung)
    _, oben = spitze(tab, zelle, schluessel, "eoc", False)
    e = tab["zellen"][zelle]["methoden"]
    adaptiv = [v for v in schluessel if v != P.GLEICH]
    schlechter = [anzeige_name(v, zelle) for v in adaptiv if zellen_kategorie(zelle, e[v]) == "hinten"]
    offen = [anzeige_name(v, zelle) for v in adaptiv if zellen_kategorie(zelle, e[v]) == "offen"]
    return [anzeige_name(v, zelle) for v in oben], schlechter, offen


def frisch_gegen_gleich(tab: dict, zelle: str) -> dict:
    """Die frisch simulierte Gegenprobe einer Lkw-Zelle gegen gleich verteilt (gepaart, Opportunitätskosten): Verfahrensschlüssel je Ausgang."""
    aus = {"besser": [], "schlechter": [], "offen": []}
    namen = {"vorn": "besser", "hinten": "schlechter", "gleich": "offen"}
    for s in P.VOREINSTELLUNGEN:
        e = tab["frisch"][zelle]["methoden"][s]
        aus[namen[lage_gegen_gleich(-e["d_eoc"], e["se_d_eoc"])]].append(s)
    return aus


def verdict_frisch(besser: list, schlechter: list, offen: list):
    """Satz zur frisch simulierten Gegenprobe; die Listen enthalten Namen."""
    satz = ("Frisch simuliert, gepaart gegen gleich verteilt: besser (mehr als 2 Standardfehler): "
            f"{aufzaehlung(besser) or 'keines'}; schlechter: {aufzaehlung(schlechter) or 'keines'}; nicht unterschieden (höchstens 2 Standardfehler): "
            f"{aufzaehlung(offen) or 'keines'}.")
    return ("warning" if schlechter else "info"), satz


def vehikel_lauf(modus: str, je: int, verfahren: str, seed: int) -> Lauf:
    return ein_lauf(Settings(lage="lkw_crn" if modus == "gemeinsam" else "lkw", je=je, verfahren=verfahren, n0=5, seed=seed))

