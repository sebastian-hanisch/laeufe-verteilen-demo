"""Orakel zur Lkw-Abfertigung:

* gemeinsame Zufallszahlen: eine naive Fassung mit einzelnen Lkw, Warteschlangen und Ereignisliste bekommt dieselben Ströme und muss dieselben Kosten liefern;
* die Synchronisierung „je Zweck“ als Gleichheit von Zahlenfolgen, an einem Beispiel mit drei Lkw von Hand;
* die exakte Wahrheit gegen einen eigenen Aufbau der Markov-Kette mit Matrixexponential (kleine Anlage)."""

import heapq
import itertools

import numpy as np
import pytest
from scipy.linalg import expm

import lfv_crn as CRN
import lfv_rng as R
import lfv_vehikel as V


def naiv(s, ziehe, T=V.SCHICHT, lam=V.LAMBDA, raten=V.RATEN, cap=(V.C1, V.C2, V.C3), reihenfolge=(2, 1, 0)):
    """Jeder Lkw einzeln: Warteschlangen, Ereignisliste (Heap). Gibt (Kosten, Endzeiten, Dauern je Stufe in Beginnreihenfolge, Ankunftszeiten) zurück."""
    verbraucht = [0, 0, 0, 0]

    def naechste(zweck):
        z = ziehe(zweck, verbraucht[zweck])
        verbraucht[zweck] += 1
        return z

    ereignisse = []
    zaehler = itertools.count()
    heapq.heappush(ereignisse, (naechste(0) / lam, next(zaehler), "an", None, None))
    wart = [[], [], []]
    laeuft = [0, 0, 0]
    ankunft, abgang, ankunft_alle, dauern = {}, {}, [], [[], [], []]
    abgewiesen, lkw_nr = 0, 0
    while ereignisse:
        t, _, art, stufe, lkw = heapq.heappop(ereignisse)
        if t >= T:
            break
        if art == "an":
            ankunft_alle.append(t)
            if len(wart[0]) + laeuft[0] >= cap[0]:
                abgewiesen += 1
            else:
                wart[0].append(lkw_nr)
                ankunft[lkw_nr] = t
            lkw_nr += 1
            heapq.heappush(ereignisse, (t + naechste(0) / lam, next(zaehler), "an", None, None))
        else:
            laeuft[stufe] -= 1
            if stufe < 2:
                wart[stufe + 1].append(lkw)
            else:
                abgang[lkw] = t
        for i in reihenfolge:
            while wart[i] and laeuft[i] < s[i] and (i == 2 or laeuft[i] < cap[i + 1] - len(wart[i + 1]) - laeuft[i + 1]):
                naechster = wart[i].pop(0)
                d = naechste(i + 1) / raten[i]
                dauern[i].append(d)
                laeuft[i] += 1
                heapq.heappush(ereignisse, (t + d, next(zaehler), "ende", i, naechster))
    stunden = sum(abgang.get(lkw, T) - t0 for lkw, t0 in ankunft.items())
    return stunden + V.ABWEISUNG * abgewiesen, abgang, dauern, ankunft_alle


def strom_ziehung(starts_zeile):
    return lambda zweck, j: float(CRN.exp_zahlen(starts_zeile[zweck], j))


@pytest.mark.parametrize("s", [(3, 3, 4), (2, 4, 4), (8, 1, 1), (1, 1, 8), (5, 3, 2)])
def test_crn_simulator_gegen_die_fassung_mit_einzelnen_lkw(s):
    starts = CRN.stroeme(77, np.arange(12))
    kosten, _ = CRN.simuliere_je_zweck(s, starts)
    for r in range(12):
        soll = naiv(s, strom_ziehung(starts[r]))[0]
        assert kosten[r] == pytest.approx(soll, rel=1e-9)


@pytest.mark.parametrize("s", [(3, 3, 4), (6, 2, 2)])
def test_die_reihenfolge_der_stufen_aendert_nichts(s):
    """Nach jedem Ereignis beginnt je Stufe höchstens eine Bedienung; die Nummerierung hängt nicht an der Prüfreihenfolge."""
    starts = CRN.stroeme(3, np.arange(4))
    for r in range(4):
        a = naiv(s, strom_ziehung(starts[r]), reihenfolge=(2, 1, 0))
        b = naiv(s, strom_ziehung(starts[r]), reihenfolge=(0, 1, 2))
        assert a[0] == b[0] and a[2] == b[2]


def test_ankuenfte_und_k_te_dauern_sind_in_allen_verteilungen_bitgleich():
    starts = CRN.stroeme(11, np.array([5]))
    protokolle = {s: CRN.simuliere_je_zweck(s, starts, protokoll=True)[2] for s in V.verteilungen(15)}
    erste = protokolle[(2, 2, 6)]
    for s, p in protokolle.items():
        assert p["ankunft"] == erste["ankunft"], s
        for i in range(3):
            mu = V.RATEN[i]
            gemeinsam = min(len(p["dauer"][i]), len(erste["dauer"][i]))
            assert gemeinsam > 20
            assert p["dauer"][i][:gemeinsam] == erste["dauer"][i][:gemeinsam], (s, i)
            assert p["dauer"][i][3] == float(CRN.exp_zahlen(starts[0, i + 1], 3)) / mu


def test_stroeme_haengen_nur_an_seed_schicht_und_zweck_und_ueberschneiden_sich_nicht():
    a = CRN.stroeme(1, np.arange(40000))
    assert np.array_equal(a[1234], CRN.stroeme(1, np.array([1234]))[0])
    # SplitMix64-Ströme sind Abschnitte einer einzigen Folge: Start = Position · G (mod 2^64). Alle Startpositionen müssen weiter auseinanderliegen,
    # als eine Schicht Zahlen verbraucht (unter 1 000 je Strom).
    inverse = np.uint64(pow(0x9E3779B97F4A7C15, -1, 2 ** 64))
    with np.errstate(over="ignore"):
        positionen = np.sort((a.ravel() * inverse))
    assert np.diff(positionen).min() > 10_000


def feste_zahlen(tabelle):
    def ziehe(zweck, zeilen, nummer):
        return np.array([tabelle[zweck][min(int(n), len(tabelle[zweck]) - 1)] for n in np.atleast_1d(nummer)], dtype=float)

    return ziehe


# drei Lkw, Ankunft bei 0, 1, 2; Stufe 1 braucht 10, 2, 3 (nach Bedienbeginn), Stufe 2 braucht 5, 1, 4; Stufe 3 dauert nichts; Raten 1
ANKUNFT = [0.0, 1.0, 1.0, 1000.0]
MINI = {0: ANKUNFT, 1: [10.0, 2.0, 3.0, 99.0], 2: [5.0, 1.0, 4.0, 99.0], 3: [0.0, 0.0, 0.0, 0.0]}


@pytest.mark.parametrize("plaetze,minuten,austritte", [(1, 48.0, [15, 16, 20]), (2, 28.0, [14, 8, 9])])
def test_drei_lkw_von_hand_je_zweck(plaetze, minuten, austritte):
    """Mit zwei Kräften an Stufe 1 überholen Lkw 2 und 3 den ersten; die k-te begonnene Bedienung der Stufe 2 bekommt die k-te Zahl.
    Austritte 14, 8, 9 (28 Lkw-Zeiteinheiten) statt 15, 16, 20 (48) mit einer Kraft."""
    s = (plaetze, 1, 3)
    kw = dict(T=100.0, lam=1.0, raten=(1.0, 1.0, 1.0), c=(50, 50, 50))
    kosten, abg, log = CRN.simuliere_je_zweck(s, np.zeros((1, 4), dtype=np.uint64), ziehe=feste_zahlen(MINI), protokoll=True, **kw)
    assert abg[0] == 0 and kosten[0] == minuten == sum(a - b for a, b in zip(austritte, (0, 1, 2)))
    assert sorted(log["ende"]) == sorted(austritte)
    assert log["dauer"][1] == [5.0, 1.0, 4.0]
    soll, abgang, dauern, _ = naiv(s, lambda z, j: MINI[z][j], **{"T": 100.0, "lam": 1.0, "raten": (1.0, 1.0, 1.0), "cap": (50, 50, 50)})
    assert soll == minuten and [abgang[i] for i in range(3)] == austritte and dauern[1] == [5.0, 1.0, 4.0]


def test_je_lkw_gaebe_andere_zahlen():
    """Hinge die Dauer an der Nummer des Lkw statt an der Nummer des Bedienbeginns, kämen andere Austritte heraus (26 statt 28 Zeiteinheiten)."""
    # an Stufe 2 beginnen Lkw 2, 3, 1; „je Lkw“ gäbe ihnen 1, 4, 5 statt 5, 1, 4
    je_lkw = {**MINI, 2: [1.0, 4.0, 5.0, 99.0]}
    kosten, _ = CRN.simuliere_je_zweck((2, 1, 3), np.zeros((1, 4), dtype=np.uint64), ziehe=feste_zahlen(je_lkw), T=100.0, lam=1.0, raten=(1.0, 1.0, 1.0),
                                       c=(50, 50, 50))
    assert kosten[0] == 26.0


# --- exakte Wahrheit ----------------------------------------------------------------------------------------------------------------------------

def generator(s, c, lam, raten):
    zustaende = list(itertools.product(range(c[0] + 1), range(c[1] + 1), range(c[2] + 1)))
    index = {z: i for i, z in enumerate(zustaende)}
    Qm = np.zeros((len(zustaende),) * 2)
    for z in zustaende:
        a, b, d = z
        uebergaenge = []
        if a < c[0]:
            uebergaenge.append(((a + 1, b, d), lam))
        r1 = max(min(a, s[0], c[1] - b), 0) * raten[0]
        if r1:
            uebergaenge.append(((a - 1, b + 1, d), r1))
        r2 = max(min(b, s[1], c[2] - d), 0) * raten[1]
        if r2:
            uebergaenge.append(((a, b - 1, d + 1), r2))
        r3 = min(d, s[2]) * raten[2]
        if r3:
            uebergaenge.append(((a, b, d - 1), r3))
        for ziel, rate in uebergaenge:
            Qm[index[z], index[ziel]] += rate
            Qm[index[z], index[z]] -= rate
    return zustaende, Qm


@pytest.mark.parametrize("s", [(1, 1, 1), (2, 1, 2), (1, 2, 1)])
def test_wahrheit_gegen_matrixexponential(s):
    c, lam, raten, T = (2, 2, 2), 3.0, (4.0, 3.0, 2.5), 1.7
    zust, Qm = generator(s, c, lam, raten)
    n = len(zust)
    # ∫0^T p(t) dt über die erweiterte Matrix [[Q, I], [0, 0]]
    gross = np.zeros((2 * n, 2 * n))
    gross[:n, :n] = Qm
    gross[:n, n:] = np.eye(n)
    integral = expm(gross * T)[:n, n:][zust.index((0, 0, 0))]
    kosten = np.array([sum(z) + V.ABWEISUNG * lam * (z[0] == c[0]) for z in zust])
    assert V.wahrheit(s, T=T, lam=lam, raten=raten, c=c) == pytest.approx(float(integral @ kosten), rel=1e-9)


def test_wahrheit_der_besten_verteilungen():
    wahr = V.wahrheit_alle(V.verteilungen(15))
    ordnung = np.argsort(wahr)
    assert V.verteilungen(15)[ordnung[0]] == (3, 3, 4)
    assert wahr[ordnung[0]] == pytest.approx(80.488, abs=5e-4)
    assert wahr[ordnung[1]] - wahr[ordnung[0]] == pytest.approx(0.111, abs=5e-4)
    assert wahr[ordnung[2]] - wahr[ordnung[0]] == pytest.approx(3.231, abs=5e-4)


def test_unabhaengige_simulation_trifft_die_wahrheit():
    for s in ((3, 3, 4), (6, 2, 2)):
        x = V.simuliere_schichten(s, 20000, 99)[0]
        assert abs(x.mean() - V.wahrheit(s)) < 4 * x.std(ddof=1) / np.sqrt(x.size)


def test_langsame_schleife_des_vehikels_gleich_vektorisiert():
    for j in range(3):
        start = R.strom_start(4, V.ZWECK_SIMULATION, 334, j)
        assert V.simuliere((3, 3, 4), 1, start)[0][0] == pytest.approx(V.simuliere_langsam((3, 3, 4), start)[0], rel=1e-12)
