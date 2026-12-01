"""Jede Zahl der README (und der festen App-Texte) wird nachgerechnet.

Exakte Werte werden hier neu gerechnet. Gemessene Werte werden mit den eingefrorenen Tabellen verglichen, deren Prüflauf (`tools/lfv_make_tables.py --check`) und
`tests/test_daten.py` eine Teilmenge neu rechnen. Die Tabellen der README erzeugen dieselben Funktionen, die hier prüfen (`tools/lfv_readme_tabellen.py`).
Zu den Zählungen gibt es zusätzlich eine neu gerechnete Teilmenge mit Band."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import lfv_core as K
import lfv_evaluation as ev
import lfv_messung as MS
import lfv_ocba as O
import lfv_zellen as P
import lfv_vehikel as V
import lfv_vorrat as W
from lfv_format import anteil, zahl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import lfv_readme_tabellen as RT  # noqa: E402

README = (ROOT / "README.md").read_text(encoding="utf-8")
APP = (ROOT / "app.py").read_text(encoding="utf-8")
TAB = ev.tabellen()


def steht(*teile, text=README):
    for t in teile:
        assert t in text, t


def z(zelle):
    return TAB["zellen"][zelle]["methoden"]


def f3(x):
    return zahl(x, 3)


def hinten(zelle, schluessel):
    return ev.zellen_kategorie(zelle, z(zelle)[schluessel]) == "hinten"


# --- Tabellen ------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("zeilen", [
    RT.zaehlung(TAB), RT.anlauf_kurve(TAB), RT.anlauf_kurve(TAB, "gestreut"), RT.budget(TAB, "unguenstig"), RT.budget(TAB, "gestreut"), RT.anlauf32(TAB),
    RT.strukturen(TAB), RT.lkw(TAB, "unabhaengig"), RT.lkw(TAB, "gemeinsam"), RT.frisch(TAB), RT.zweit(TAB)],
    ids=["zaehlung", "kurve", "kurve_gestreut", "budget", "budget_gestreut", "anlauf32", "strukturen", "lkw", "lkw_gemeinsam", "frisch", "zweit"])
def test_tabelle_der_readme_stimmt_mit_den_daten(zeilen):
    steht("\n".join(zeilen))


# --- Kernaussage und Zählung ------------------------------------------------------------------------------------------------------------------

def zahlen(s, schwelle=P.SCHWELLE_PCS, aufgaben=P.AUFGABEN, tab=None):
    zk = ev.zaehle(tab or TAB, s, aufgaben, schwelle)
    return len(zk["vorn"]), len(zk["hinten"]), len(zk["offen"])


def test_kernaussage_zaehlung():
    assert zahlen("kg/student/5")[:2] == (43, 0) and zahlen("toptwo/t/5")[:2] == (43, 0)
    assert zahlen("ocba/eigen/5")[:2] == (40, 3) and zahlen("halving/runde/0")[:2] == (29, 13)
    flach = " ".join(README.split())
    steht("Von 45 Aufgaben lagen Knowledge Gradient (Student) und Top-Two (t) in 43 vorn und in keiner dahinter, OCBA mit eigener Varianz in 40 vorn und in 3 dahinter, "
          "Sequential Halving je Runde in 29 vorn und in 13 dahinter",
          "(OCBA, Knowledge Gradient und Top-Two mit einem Anlauf von 5 Läufen je Variante, Sequential Halving je Runde ohne Anlauf)", text=flach)
    assert P.VOREINSTELLUNGEN == ("ocba/eigen/5", "kg/student/5", "toptwo/t/5", "halving/runde/0")
    assert zahlen("kg/eingesetzt/5")[:2] == (43, 0) and zahlen("toptwo/normal/5")[:2] == (43, 0) and zahlen("halving/alle/0")[:2] == (40, 4)
    assert zahlen("toptwo/normal/5", 0.0)[1] == 1
    assert all(zahlen(s, 0.0)[1] == 0 for s in ("kg/student/5", "kg/eingesetzt/5", "toptwo/t/5"))
    assert zahlen("halving/runde/0", 0.0)[1] == 14 and zahlen("halving/alle/0", 0.0)[1] == 5
    assert zahlen("kg/student/5", 0.0)[0] == 45 and zahlen("kg/student/5")[0] == 43
    steht("kamen ebenfalls auf 43 vorn und 0 dahinter. Sequential Halving mit allen Läufen: 40 vorn, 4 dahinter.",
          "Ohne die Schwelle 0,005 liegt Top-Two mit Normal-Posterior in einer Aufgabe dahinter, Sequential Halving je Runde in 14 statt 13 und mit allen Läufen in 5 statt 4; "
          "Knowledge Gradient (Student) liegt dann in 45 statt 43 Aufgaben vorn.", text=flach)


def test_zweiter_seed():
    tab2 = {"zellen": TAB["zweit"]}
    aufgaben = P.zweit_aufgaben()
    assert len(aufgaben) == 37
    for s in ("kg/student/5", "toptwo/t/5"):
        assert zahlen(s, aufgaben=aufgaben)[:2] == zahlen(s, aufgaben=aufgaben, tab=tab2)[:2] == (35, 0)
    a, b = zahlen("ocba/eigen/5", aufgaben=aufgaben), zahlen("ocba/eigen/5", aufgaben=aufgaben, tab=tab2)
    assert (a[0], a[1], b[0], b[1]) == (32, 3, 33, 3)
    h1, h2 = zahlen("halving/runde/0", aufgaben=aufgaben)[1], zahlen("halving/runde/0", aufgaben=aufgaben, tab=tab2)[1]
    assert (h1, h2) == (13, 10)
    steht("blieb es bei 35 vorn und 0 dahinter für Knowledge Gradient (Student) und Top-Two (t); bei OCBA 33 statt 32 vorn", "bei Sequential Halving je Runde 10 statt 13 dahinter",
          "13 von 45, mit zweitem Seed 10 von 37")


def test_wo_ocba_und_halving_hinten_liegen():
    ocba = ev.zaehle(TAB, "ocba/eigen/5")["hinten"]
    assert sorted(ocba) == sorted([P.syn(5, 100, "unguenstig"), P.syn(20, 100, "unguenstig"), P.syn(20, 30, "laut")])
    sh = ev.zaehle(TAB, "halving/runde/0")["hinten"]
    assert sum(1 for c in sh if P.zerlege(c)["k"] == 5) == 10
    steht("Von den 13 Rückständen von Sequential Halving je Runde sind 10 bei k = 5.")
    # „knapp über der Schwelle“: bei k = 5 liegen mehrere Rückstände unter 0,015
    assert sum(1 for c in sh if P.zerlege(c)["k"] == 5 and z(c)["halving/runde/0"]["d_pcs"] > -0.015) >= 5


@pytest.mark.parametrize("schluessel", ["kg/student/5", "toptwo/t/5"])
def test_neu_gerechnete_teilmenge_nie_mehr_als_zwei_zellen_dahinter(schluessel):
    """Zähl-Gegenprobe zur Aussage „in keiner dahinter“: die 16 Aufgaben mit k = 5 und 20 und 10 oder 30 je Variante, neu gerechnet mit einem dritten Seed
    und 2 000 Auswahlen. Knappe Zellen können mit dem Zufall kippen, deshalb ein Band."""
    dahinter = []
    for zelle in [c for c in P.FEST32 if P.zerlege(c)["k"] in (5, 20) and P.zerlege(c)["tk"] in (10, 30)]:
        ref = MS.rechne(zelle, P.GLEICH, 2000, 4711)
        e = MS.zusammenfassen(MS.rechne(zelle, schluessel, 2000, 4711), ref)
        if ev.zellen_kategorie(zelle, e) == "hinten":
            dahinter.append(zelle)
    assert len(dahinter) <= 2, dahinter


# --- Anlauf --------------------------------------------------------------------------------------------------------------------------------

def test_anlauf_kurve_saetze():
    zelle = P.syn(10, 30, "unguenstig")
    exakt = K.pcs_gleich_exakt([0.5] + [0.0] * 9, 1.0, 30)
    steht(f"gleich verteilt {f3(z(zelle)[P.GLEICH]['pcs'])} (exakt {f3(exakt)})")
    unter = [s for s in P.kurven_verfahren("unguenstig") if s != P.GLEICH and ev.kategorie(z(zelle)[s]["d_pcs"], z(zelle)[s]["se_d_pcs"], 0.005) == "hinten"]
    assert sorted(unter) == ["halving/runde/0", "ocba/eigen/2", "ocba/eigen/3", "ocba/gepoolt/2"]
    steht("nur OCBA mit eigener Varianz (n0 = 2 und 3) und mit gepoolter Varianz (n0 = 2)")
    steht(f"Sequential Halving je Runde (ohne n0) lag mit {f3(z(zelle)['halving/runde/0']['pcs'])} ebenfalls darunter")
    for fassung in ("eigen", "gepoolt"):
        assert max(z(zelle)[f"ocba/{fassung}/{n}"]["pcs"] for n in P.N0_RASTER) == z(zelle)[f"ocba/{fassung}/20"]["pcs"] and max(P.N0_RASTER) == 20
    alle_ocba = {s: e["pcs"] for s, e in z(zelle).items() if s.startswith("ocba/")}
    assert max(alle_ocba, key=alle_ocba.get) == "ocba/gepoolt/20"                      # der größte OCBA-Wert überhaupt ist der gepoolte
    steht(f"{f3(z(zelle)['ocba/eigen/20']['pcs'])} ist der größte gemessene Wert von OCBA mit eigener Varianz, mit gepoolter Varianz sind es "
          f"{f3(z(zelle)['ocba/gepoolt/20']['pcs'])}; beide liegen am Rand des Rasters")
    g = P.syn(10, 30, "gestreut")
    assert all(ev.kategorie(z(g)[f"ocba/eigen/{n}"]["d_pcs"], z(g)[f"ocba/eigen/{n}"]["se_d_pcs"], 0.005) == "vorn" for n in P.N0_RASTER)
    steht(f"Gestreut, ebenfalls 30 je Variante (gleich verteilt {f3(z(g)[P.GLEICH]['pcs'])}), lag OCBA mit eigener Varianz für jedes n0 darüber")


def test_anlauf_32_saetze():
    def n(s):
        return len(ev.zaehle(TAB, s, P.FEST32)["hinten"])

    assert n("ocba/eigen/2") == 12 and n("ocba/gepoolt/2") == 3
    steht("Gepoolte Varianz senkte die Rückstände von OCBA bei n0 = 2 von 12 auf 3")
    falsch = [c for c in P.FEST32 if not P.annahme_gleiche_streuung_gilt(c)]
    assert len(falsch) == 8 and len(P.FEST32) == 32
    steht("Dabei ist die Annahme gleicher Streuungen in 8 der 32 Aufgaben falsch,\nund n0 = 2 liegt unter dem n0 ≥ 5, das die zitierte OCBA-Prozedur verlangt.")
    # App: „Gepoolte Varianz hilft, wo die Streuungen gleich sind“: bei n0 = 2 in keiner der 24 Aufgaben mit gleichen Streuungen schlechter als eigene Varianz
    gleiche = [c for c in P.FEST32 if c not in falsch]
    assert len(gleiche) == 24 and all(z(c)["ocba/gepoolt/2"]["pcs"] >= z(c)["ocba/eigen/2"]["pcs"] for c in gleiche)
    steht("Die zitierte OCBA-Prozedur verlangt n0 ≥ 5; n0 = 2 und 3 liegen außerhalb dieser", text=APP)
    steht("Die zitierte Prozedur verlangt n0 ≥ 5; die Messungen mit n0 = 2 und 3 liegen außerhalb dieser Vorgabe.")
    c = P.syn(100, 30, "unguenstig")
    steht(f"{f3(z(c)['kg/eingesetzt/2']['pcs'])} / {f3(z(c)['kg/eingesetzt/3']['pcs'])} / {f3(z(c)['kg/eingesetzt/5']['pcs'])} bei n0 = 2 / 3 / 5; gleich verteilt {f3(z(c)[P.GLEICH]['pcs'])}")
    t = P.syn(100, 10, "treppe")
    steht(f"k = 100, Treppe, 10 je Variante {f3(z(t)['kg/student/5']['pcs'])} gegen {f3(z(t)['kg/eingesetzt/5']['pcs'])} (eingesetzt)")


def test_rechnung_zum_anlauf():
    p2 = float(stats.chi2.cdf(0.01 * 1, 1))
    p5 = float(stats.chi2.cdf(0.01 * 4, 4))
    assert p2 == pytest.approx(2 * stats.norm.cdf(0.1) - 1)
    for text in (README, APP):
        steht("8,0 %", "56 %", "0,02 %", text=text)
    assert anteil(p2) == "8,0 %" and zahl(100 * (1 - (1 - p2) ** 10), 0) == "56" and anteil(p5, 2) == "0,02 %"
    a = O.ocba_anteile(np.array([[0.3, 0.0, 0.0]]), np.array([[1.0, 0.01, 1.0]]), np.array([0]))[0]
    assert a[1] / a[2] == pytest.approx(0.01)


def test_ocba_rate_gestuft():
    """OCBA-Anteile mit wahren Parametern gegen die ratenoptimale Verteilung (Glynn und Juneja) in der Treppe mit k = 3, Abstände 1 und 2, Streuung 1."""
    abst = np.array([1.0, 2.0])

    def rate(a):
        return float(np.min(abst ** 2 / (2 * (1 / a[1:] + 1 / a[0]))))

    def rate_bei(ab):
        lo, hi = 0.0, float(min(abst ** 2) * ab / 2)
        for _ in range(200):
            m = (lo + hi) / 2
            if ab + sum(1 / (d ** 2 / (2 * m) - 1 / ab) for d in abst) <= 1:
                lo = m
            else:
                hi = m
        return lo

    lo, hi = 0.01, 0.99
    for _ in range(200):
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        lo, hi = (a, hi) if rate_bei(a) < rate_bei(b) else (lo, b)
    optimal = rate_bei(lo)
    ocba = O.ocba_anteile(np.array([[0.0, -1.0, -2.0]]), np.ones((1, 3)), np.array([0]))[0]
    steht(f"das {f3(rate(ocba) / optimal)}-Fache der besten Fehlerrate (Gleichverteilung {f3(rate(np.full(3, 1 / 3)) / optimal)})")


# --- Budget --------------------------------------------------------------------------------------------------------------------------------

def kategorien(lage, s):
    return [ev.kategorie(x["d_pcs"], x["se_d_pcs"], P.SCHWELLE_PCS) for _, x, _ in ev.e3_zeilen(TAB, lage, s)]


def test_budget_saetze():
    assert kategorien("unguenstig", "ocba/eigen/5") == ["vorn", "vorn", "vorn", "hinten", "hinten"]
    assert kategorien("unguenstig", "ocba/eigen/2") == ["vorn", "hinten", "hinten", "hinten", "hinten"]
    assert kategorien("gestreut", "ocba/eigen/5") == ["vorn"] * 5
    assert kategorien("gestreut", "ocba/eigen/2") == ["vorn", "vorn", "vorn", "offen", "offen"]
    steht("OCBA mit n0 = 5 liegt bis 30 je Variante über gleich verteilt und ab 50 darunter; mit n0 = 2 liegt es nur bei 10 darüber.")
    vorsprung = [x["d_pcs"] for _, x, _ in ev.e3_zeilen(TAB, "gestreut", "ocba/eigen/2")]
    assert all(a > b for a, b in zip(vorsprung, vorsprung[1:]))
    for tk in (30, 50, 100):
        c = P.syn(10, tk, "gestreut")
        assert z(c)["toptwo/t/5"]["pcs"] > z(c)["ocba/eigen/5"]["pcs"]
    steht("die gemessenen Werte von Top-Two (n0 = 5) liegen bei 30, 50 und 100 höher", "bei 50 und 100 ist er nicht mehr von null zu unterscheiden")


def test_abgestimmtes_n0_bei_hundert_je_variante():
    (k5, n5, x5, g5), (k20, n20, x20, g20) = ev.e3_rand(TAB)
    assert (k5, k20) == (5, 20) and n5 == n20 == 50
    for x in (x5, x20):
        assert ev.lage_gegen_gleich(x["d_pcs"], x["se_d_pcs"], 0.005) == "knapp_vorn"       # mehr als 2 SE, aber unter der Schwelle
    alt5, alt20 = z(P.syn(5, 100, "unguenstig"))["ocba/eigen/5"], z(P.syn(20, 100, "unguenstig"))["ocba/eigen/5"]
    assert hinten(P.syn(5, 100, "unguenstig"), "ocba/eigen/5") and hinten(P.syn(20, 100, "unguenstig"), "ocba/eigen/5")
    steht(f"gemessen {f3(x5['pcs'])} gegen {f3(g5['pcs'])} bzw. {f3(x20['pcs'])} gegen {f3(g20['pcs'])}", f"(n0 = 5: {f3(alt5['pcs'])} bzw. {f3(alt20['pcs'])}, darunter)",
          "beide knapp darüber: mehr als 2 SE, aber weniger als die Schwelle 0,005, nahe an der Obergrenze 1")
    assert min(g5["pcs"], g20["pcs"]) > 0.99


# --- Streuungen ------------------------------------------------------------------------------------------------------------------------------

def spanne(zelle, einstellung):
    werte = [z(zelle)[s]["pcs"] for s in ev.gruppe(TAB, zelle, einstellung)[1:]]
    return max(werte) - min(werte)


def test_spannen_bei_ungleichen_streuungen():
    zellen = [P.syn(k, 30, s) for k in (5, 20) for s in ("laut", "leise")]
    std = [spanne(c, "standard") for c in zellen]
    abg = [spanne(c, "abgestimmt") for c in zellen]
    steht(f"{f3(min(std))} bis {f3(max(std))} (Standard) bzw. {f3(min(abg))} bis {f3(max(abg))} (abgestimmt)")


def test_welche_standardfassungen_darunter_liegen():
    unter = {c: [s for s in P.VOREINSTELLUNGEN if hinten(c, s)] for c in P.STRUKTUR_ZELLEN}
    sh, ocba = "halving/runde/0", "ocba/eigen/5"
    assert unter == {P.syn(5, 30, "unguenstig"): [sh], P.syn(5, 30, "laut"): [sh], P.syn(5, 30, "leise"): [],
                     P.syn(20, 30, "unguenstig"): [], P.syn(20, 30, "laut"): [ocba, sh], P.syn(20, 30, "leise"): []}
    steht("Sequential Halving je Runde bei k = 5 (gleiche Streuungen und beste laut) und bei k = 20 (beste laut), OCBA bei k = 20 (beste laut). Bei „beste leise“ lag keine Standardfassung darunter.")
    c = P.syn(5, 30, "unguenstig")
    steht(f"Gemessen liegt Sequential Halving je Runde bei k = 5 darunter ({f3(z(c)[sh]['pcs'])} gegen {f3(z(c)[P.GLEICH]['pcs'])})")


def test_wer_unter_den_abgestimmten_fuehrt():
    erwartet = {P.syn(5, 30, "unguenstig"): "kg", P.syn(5, 30, "laut"): "kg", P.syn(20, 30, "unguenstig"): "kg", P.syn(20, 30, "laut"): "toptwo",
                P.syn(5, 30, "leise"): "ocba", P.syn(20, 30, "leise"): "ocba"}
    for c, familie in erwartet.items():
        _, oben = ev.spitze(TAB, c, ev.gruppe(TAB, c, "abgestimmt"), "pcs", True)
        assert len(oben) == 1 and oben[0].startswith(familie + "/"), (c, oben)
    assert P.gepoolt(TAB["abgestimmt"][P.syn(20, 30, "unguenstig")]["kg"])
    for k in (5, 20):
        assert P.gepoolt(TAB["abgestimmt"][P.syn(k, 30, "leise")]["ocba"])


# --- Lkw-Abfertigung ---------------------------------------------------------------------------------------------------------------------------

def test_wahrheit_und_modellzahlen():
    wahr = np.sort(V.wahrheit_alle(V.verteilungen(15)))
    steht(f"beste (3,3,4) mit {zahl(wahr[0], 3)}, dann (2,4,4) mit +{zahl(wahr[1] - wahr[0], 3)} und (2,3,5) mit +{zahl(wahr[2] - wahr[0], 3)}")
    steht("Die zwei besten liegen nur 0,111 auseinander")
    assert zahl(wahr[1] - wahr[0], 3) == "0,111"


def test_vorrat_zahlen(vorrat):
    for modus, v_text, z_text in (("unabhaengig", "0,62", "2,5"), ("gemeinsam", "0,23", "0,9")):
        assert zahl(TAB["vorrat"][modus]["verschiebung_max"], 2) == v_text and zahl(TAB["vorrat"][modus]["z_max"], 1) == z_text
        assert zahl(float(np.abs(vorrat.verschiebung[modus]).max()), 2) == v_text
    steht("größte Verschiebung unabhängig 0,62, entsprechend 2,5 SE des Spaltenmittels; gemeinsam 0,23, 0,9 SE")
    kor = TAB["vorrat"]["gemeinsam"]
    steht(f"Median {f3(kor['median'])}, von {f3(kor['min'])} bis {zahl(kor['max'], 4)} (am höchsten zwischen (3,5,2) und (4,4,2))")
    assert kor["max"] < 1 and f3(kor["max"]) == "1,000"                # mit drei Stellen sähe es wie Gleichheit aus
    steht("zahl(kor['max'], 4)", text=APP)
    matrix = vorrat.korrelation("gemeinsam")
    i, j = np.unravel_index(np.argmax(matrix - np.eye(15) * 2), matrix.shape)
    assert {W.namen()[i], W.namen()[j]} == {"(3,5,2)", "(4,4,2)"}
    b, zweite = np.argsort(vorrat.wahrheit)[:2]
    assert zahl(float(vorrat.standardfehler["unabhaengig"].max()), 2) == "0,28"
    je_verteilung = vorrat.kosten["unabhaengig"].std(axis=0)
    steht("der SE eines Spaltenmittels reicht bis 0,28", f"Streuungen der Schichtkosten von {zahl(je_verteilung.min(), 0)} bis {zahl(je_verteilung.max(), 0)} je Verteilung")
    streu = [float(np.std(vorrat.kosten[m][:, b] - vorrat.kosten[m][:, zweite])) for m in ("unabhaengig", "gemeinsam")]
    steht(f"sinkt von {zahl(streu[0], 1)} auf {zahl(streu[1], 1)}")


def test_lkw_unabhaengig_saetze():
    pcs = []
    for tk in (10, 30, 100):
        c = P.veh(tk, "unabhaengig")
        std, abg = ev.gruppe(TAB, c, "standard")[1:], ev.gruppe(TAB, c, "abgestimmt")[1:]
        assert all(ev.zellen_kategorie(c, z(c)[s]) == "vorn" for s in std + abg)
        assert max(abg, key=lambda s: z(c)[s]["eoc"]).startswith("halving/")
        if tk > 10:
            assert max(std, key=lambda s: z(c)[s]["eoc"]) == "halving/runde/0"
        pcs += [z(c)[s]["pcs"] for s in [P.GLEICH, *std, *abg]]
    steht(f"Die PCS liegt dort bei den Fassungen der Tabelle zwischen {zahl(min(pcs), 2)} und {zahl(max(pcs), 2)}", "Alle vier lagen mit Standard und abgestimmt bei jedem Budget vor der Gleichverteilung.",
          "Unter den abgestimmten hatte Sequential Halving bei jedem Budget die größten EOC.", "bei 30 und 100\n  dagegen die größten EOC der vier Standardfassungen")


def test_lkw_gemeinsam_saetze():
    schlechter = {tk: ev.e5_auswertung(TAB, P.veh(tk, "gemeinsam"), "standard")[1] for tk in (10, 30, 100)}
    assert schlechter[10] == ["OCBA (eigene Varianz, n0 = 5)", "Top-Two (t-Posterior, n0 = 5)"]
    assert schlechter[30] == ["Top-Two (t-Posterior, n0 = 5)"] and schlechter[100] == []
    c = P.veh(100, "gemeinsam")
    assert all(ev.zellen_lage(c, z(c)[s]) == "gleich" for s in ev.gruppe(TAB, c, "standard")[1:])      # „offen“ heißt hier höchstens 2 SE
    for tk, vorlauf in ((10, "halving/alle/0"), (30, "halving/alle/3")):
        cc = P.veh(tk, "gemeinsam")
        assert ev.spitze(TAB, cc, ev.gruppe(TAB, cc, "standard"), "eoc", False)[1] == ["halving/runde/0"]
        assert ev.spitze(TAB, cc, ev.gruppe(TAB, cc, "abgestimmt"), "eoc", False)[1] == [vorlauf]
    werte = [z(c)[s]["eoc"] for e in ("standard", "abgestimmt") for s in ev.gruppe(TAB, c, e)]
    steht(f"EOC {f3(min(werte))} bis {f3(max(werte))}")
    assert len(ev.spitze(TAB, c, ev.gruppe(TAB, c, "standard"), "eoc", False)[1]) > 1 and len(ev.spitze(TAB, c, ev.gruppe(TAB, c, "abgestimmt"), "eoc", False)[1]) > 1
    # Vergleich mit der früheren Rechnung (Synchronisierung je Lkw): was sich geändert hat
    assert ev.zellen_kategorie(P.veh(30, "gemeinsam"), z(P.veh(30, "gemeinsam"))["ocba/eigen/5"]) == "vorn"
    for tk, soll in ((10, "vorn"), (30, "gleich")):
        cc = P.veh(tk, "gemeinsam")
        assert ev.zellen_lage(cc, z(cc)[TAB["abgestimmt"][cc]["toptwo"]]) == soll
    steht("bei 30 höchstens 2 SE davon entfernt (früher schlechter)", "frisch simuliert nicht bestätigt")


def test_frische_gegenprobe_saetze():
    abstaende = {}
    for modus in ("unabhaengig", "gemeinsam"):
        c = P.veh(30, modus)
        for s, f in TAB["frisch"][c]["methoden"].items():
            abstaende[(modus, s)] = abs(f["eoc"] - z(c)[s]["eoc"]) / math.hypot(f["se_eoc"], z(c)[s]["se_eoc"])
    gross = [k for k, a in abstaende.items() if a > 1.0]
    assert gross == [("gemeinsam", P.GLEICH)] and len(abstaende) == 10
    assert zahl(abstaende[("gemeinsam", P.GLEICH)], 1) == "2,4"
    zus = TAB["frisch_zusatz"]
    assert zus["M"] == 4000
    steht("Neun der zehn Zellen liegen höchstens 1 kombinierten SE auseinander.", "liegt 2,4 SE auseinander",
          f"4 000 Auswahlen ergab {f3(zus['eoc'])} ± {f3(zus['se_eoc'])} (Vorrat {f3(z(P.veh(30, 'gemeinsam'))[P.GLEICH]['eoc'])})")


def test_rueckfall_zahlen():
    a, b = TAB["rueckfall"][P.syn(10, 30, "unguenstig")], TAB["rueckfall"][P.syn(20, 100, "unguenstig")]
    assert (a["M"], b["M"]) == (4000, 1000)
    steht("Gemessen in der Lage „beste knapp vorn“: Diese Näherung griff bei k = 10 mit 30 je Variante (4 000 Auswahlen)",
          "bei k = 20 mit 100 je Variante (1 000 Auswahlen)")
    steht(f"(4 000 Auswahlen) in {anteil(a['anteil_16'])} der Herausforderer-Suchen, bei k = 20 mit 100 je Variante (1 000 Auswahlen) in {zahl(100 * b['anteil_16'], 0)} %",
          f"waren es {anteil(a['anteil_511'], 3)} und {anteil(b['anteil_511'])}")
    for r, text in ((a, "+0,1 ± 0,2"), (b, "−0,1 ± 0,1")):
        ist = f"{'+' if r['d'] > 0 else '−'}{zahl(abs(100 * r['d']), 1)} ± {zahl(100 * r['se_d'], 1)}"
        assert ist == text
        steht(text)


def test_frisch_gepaart_gegen_gleich_verteilt():
    minus = lambda x: ("+" if x > 0 else "−") + zahl(abs(x), 4)  # noqa: E731
    zeilen = ["| Verfahren | unabhängig | gemeinsam |", "|---|---|---|"]
    for s in P.VOREINSTELLUNGEN:
        teile = []
        for modus in ("unabhaengig", "gemeinsam"):
            e = TAB["frisch"][P.veh(30, modus)]["methoden"][s]
            teile.append(f"{minus(e['d_eoc'])} ± {zahl(e['se_d_eoc'], 4)}")
        zeilen.append(f"| {P.name(s)} | " + " | ".join(teile) + " |")
    steht("\n".join(zeilen))
    u, g = ev.frisch_gegen_gleich(TAB, P.veh(30, "unabhaengig")), ev.frisch_gegen_gleich(TAB, P.veh(30, "gemeinsam"))
    assert u == {"besser": list(P.VOREINSTELLUNGEN), "schlechter": [], "offen": []}
    assert g["besser"] == [] and g["schlechter"] == ["toptwo/t/5"] and len(g["offen"]) == 3
    assert {TAB["frisch"][P.veh(30, m)]["M"] for m in ("unabhaengig", "gemeinsam")} == {2000}
    steht("Frisch simuliert (nur bei 30 je Verteilung, 2 000 Auswahlen)")
    c = P.veh(30, "gemeinsam")
    assert TAB["frisch"][c]["methoden"]["ocba/eigen/5"]["d_eoc"] > 0 > z(c)["ocba/eigen/5"]["d_eoc"]        # „mit anderem Vorzeichen als im Vorrat“
    # Kernaussage, Zusatz: die Vorsprünge der drei anderen im Vorrat (mehr als 2 SE) bestätigt die frische Rechnung nicht
    assert all(ev.zellen_kategorie(c, z(c)[s]) == "vorn" for s in g["offen"])
    steht("allein Top-Two von gleich verteilt zu unterscheiden (schlechter); die kleinen Vorsprünge der anderen drei aus dem Vorrat bestätigt die frische Rechnung nicht.")


def test_unabhaengige_rechnung_deckt_drei_aufgaben():
    orakel = (ROOT / "tests" / "test_oracle_budget.py").read_text(encoding="utf-8")
    assert '@pytest.mark.parametrize("lage,tk", [("unguenstig", 30), ("treppe", 30), ("treppe", 100)])' in orakel
    for lage, tk in (("unguenstig", 30), ("treppe", 30), ("treppe", 100)):
        assert hinten(P.syn(5, tk, lage), "halving/runde/0")
    steht("in drei dieser Aufgaben mit k = 5 (beste knapp vorn mit 30, Treppe mit 30 und 100 je Variante; `tests/test_oracle_budget.py`)")


def test_streuungsstrukturen_und_schiefe_formen_umfang():
    import lfv_aufgaben as A

    for lage, beste, rest in (("laut", 2.0, 0.5), ("leise", 0.5, 2.0)):
        _, sigma = A.aufgabe(lage, 5, 1, 1)
        assert sigma[0, 0] == beste and set(sigma[0, 1:]) == {rest} and max(beste, rest) / min(beste, rest) == 4
    _, sigma = A.aufgabe("ungleich", 100, 200, 1)
    assert 0.5 <= sigma.min() < 0.52 and 1.95 < sigma.max() <= 2.0
    laut_leise = {P.zerlege(c)["k"] for c in P.AUFGABEN if P.zerlege(c).get("lage") in ("laut", "leise")}
    assert laut_leise == {5, 20} and any(P.zerlege(c).get("lage") == "ungleich" and P.zerlege(c)["k"] == 100 for c in P.AUFGABEN)
    schief = {(P.zerlege(c)["k"], P.zerlege(c)["tk"]) for c in P.AUFGABEN if P.zerlege(c).get("form", "normal") != "normal"}
    assert schief == {(20, 30)}
    steht("„Beste laut“ und „beste leise“ nur bei k = 5 und 20 und einem Verhältnis der Streuungen (4); zufällig ungleiche Streuungen zwischen 0,5 und 2 auch bei k = 100.",
          "Schiefe Läufe nur bei k = 20 mit 30 je Variante und an der Lkw-Abfertigung.")


# --- Rahmenzahlen ----------------------------------------------------------------------------------------------------------------------------

def test_wiederholungen_und_seeds():
    assert P.wiederholungen(P.syn(10, 30, "unguenstig")) == 10000 and P.wiederholungen(P.syn(20, 100, "treppe")) == 4000
    assert P.wiederholungen(P.veh(100, "gemeinsam")) == 4000 and P.wiederholungen(P.syn(100, 30, "treppe")) == 1000
    assert P.abstimm_wiederholungen(P.syn(5, 30, "laut")) == 4000 and P.abstimm_wiederholungen(P.syn(20, 30, "laut")) == 2000
    steht("10 000 Auswahlen je Zelle; k = 20 mit 100 je Variante und Lkw mit 100 je Verteilung 4 000; k = 100 nur 1 000 (SE bis 1,6 Punkte)",
          f"{P.SEED_MESS} und {P.SEED_STIMM}; zweiter Mess-Seed {P.SEED_ZWEIT}")
    assert zahl(100 * math.sqrt(0.25 / 1000), 1) == "1,6"
    assert len(P.AUFGABEN) == 45 and len(P.ABSTIMM_ZELLEN) == 12
    assert W.ZEILEN == 40000 and zahl(W.DATEI.stat().st_size / 1e6, 1) == "4,2"


def test_feste_zahlen_der_app():
    steht("**45 Aufgaben**: 42 synthetische", "10 000 Auswahlen je Punkt", "200 Auswahlen live", "40 000 simulierte Schichten je Verteilung", text=APP)
    steht("18 Lkw je Stunde, je Arbeitskraft 12, 8 und 6 Bedienungen je Stunde", "unter den **15** Verteilungen von 10 Arbeitskräften", text=APP)
    assert V.LAMBDA == 18 and V.RATEN == (12.0, 8.0, 6.0) and (V.C1, V.C2, V.C3) == (12, 8, 8) and V.ABWEISUNG == 3


def test_testzahl_steht_in_der_readme():
    """Ob die Zahl zur Suite passt, prüft `readme_test_counts.py` im Website-Repo; hier nur, dass eine Zahl dasteht."""
    import re

    assert re.search(r"Die Suite hat \d+ Tests", README)
