"""Lkw-Abfertigung mit gemeinsamen Zufallszahlen, synchronisiert „je Zweck ein eigener Strom“.

Je Schicht gibt es vier Ströme: Ankunft, Einfahrt, Prüfung, Laderampe.
1. Die j-te Zahl des Ankunftsstroms gibt die j-te Zwischenankunftszeit (Zahl / λ). Auch abgewiesene Lkw verbrauchen eine.
2. Der k-te Bedienbeginn auf Stufe s in dieser Schicht bekommt die k-te Zahl des Stroms s (Zahl / μ_s). Die Dauer hängt nicht am Lkw, sondern an der Nummer des Bedienbeginns.
3. Nach jedem Ereignis beginnt je Stufe höchstens eine Bedienung; die Nummerierung hängt deshalb nicht davon ab, in welcher Reihenfolge der Code die Stufen prüft.
4. Gemeinsam: die Ströme hängen an (Zufalls-Seed, Schicht, Zweck), also für alle Verteilungen gleich.

Modell wie in `lfv_vehikel`: eine Stufe beginnt eine Bedienung nur, wenn sie eine freie Arbeitskraft und einen wartenden Lkw hat und dahinter ein freier, noch nicht
vergebener Platz ist; an der vollen Einfahrt wird abgewiesen. Der Simulator rechnet Ereignis für Ereignis und über viele Schichten gleichzeitig."""

import numpy as np

import lfv_rng as R
import lfv_vehikel as V

ZWECK_CRN = 61
ANKUNFT, EINFAHRT, PRUEFUNG, RAMPE = 0, 1, 2, 3


def stroeme(seed: int, schicht_ids) -> np.ndarray:
    """Startzustände der vier Ströme je Schicht, Form (len(schicht_ids), 4)."""
    ids = np.asarray(schicht_ids, dtype=np.int64)
    return np.broadcast_to(R.strom_start(seed, ZWECK_CRN, ids[:, None], np.arange(4)[None, :]), (ids.size, 4)).copy()


def exp_zahlen(start, j) -> np.ndarray:
    """Die j-te Exponentialzahl (Mittel 1) eines Stroms (Inversionsverfahren)."""
    return -np.log1p(-R.uniform_bei(start, j))


def simuliere_je_zweck(s, starts, T: float = V.SCHICHT, lam: float = V.LAMBDA, raten=V.RATEN, c=(V.C1, V.C2, V.C3), ziehe=None, protokoll: bool = False):
    """Simuliert eine Schicht je Zeile von `starts` (N, 4) für die Verteilung s. Gibt (kosten, abgewiesen) zurück.

    `ziehe(zweck, zeilen, nummer)` kann für Tests die Exponentialzahlen ersetzen. `protokoll=True` (nur N = 1) gibt zusätzlich ein Wörterbuch mit den
    Ankunftszeiten, den Dauern in der Reihenfolge der Bedienbeginne je Stufe und den Endzeiten zurück."""
    N = starts.shape[0]
    if protokoll and N != 1:
        raise ValueError("ein Protokoll gibt es nur für eine Schicht")
    if ziehe is None:
        def ziehe(zweck, zeilen, nummer):
            return exp_zahlen(starts[zeilen, zweck], nummer)
    s = tuple(int(x) for x in s)
    grenzen = np.cumsum((0,) + s)
    spalten = grenzen[-1]
    mu = np.asarray(raten, dtype=np.float64)
    t = np.zeros(N)
    n = np.zeros((N, 3), dtype=np.int64)          # Lkw an der Stufe (wartend und in Bedienung)
    belegt = np.zeros((N, 3), dtype=np.int64)     # Bedienungen im Gang
    ende = np.full((N, spalten), np.inf)          # Endzeit je Arbeitskraft
    naechste_ankunft = ziehe(ANKUNFT, np.arange(N), np.zeros(N, dtype=np.int64)) / lam
    anzahl = np.zeros((N, 4), dtype=np.int64)     # verbrauchte Zahlen je Strom
    anzahl[:, ANKUNFT] = 1
    stunden = np.zeros(N)
    abgewiesen = np.zeros(N, dtype=np.int64)
    ids = np.arange(N)                            # ursprüngliche Zeile je aktive Zeile
    out_stunden = np.zeros(N)
    out_abgewiesen = np.zeros(N, dtype=np.int64)
    log = {"ankunft": [], "dauer": [[], [], []], "ende": []} if protokoll else None
    while ids.size:
        m = ids.size
        z = np.arange(m)
        slot = np.argmin(ende, axis=1)
        t_bed = ende[z, slot]
        ankunft_zuerst = naechste_ankunft <= t_bed
        tn = np.where(ankunft_zuerst, naechste_ankunft, t_bed)
        stunden += n.sum(axis=1) * (np.minimum(tn, T) - t)
        t = np.minimum(tn, T)
        lebt = tn < T
        # Ankünfte
        a = np.flatnonzero(lebt & ankunft_zuerst)
        if a.size:
            voll = n[a, 0] >= c[0]
            abgewiesen[a[voll]] += 1
            n[a[~voll], 0] += 1
            if log is not None:
                log["ankunft"].append(float(t[0]))
            naechste_ankunft[a] = t[a] + ziehe(ANKUNFT, ids[a], anzahl[ids[a], ANKUNFT]) / lam
            anzahl[ids[a], ANKUNFT] += 1
        # Bedienenden
        b = np.flatnonzero(lebt & ~ankunft_zuerst)
        if b.size:
            stufe = np.searchsorted(grenzen, slot[b], side="right") - 1
            ende[b, slot[b]] = np.inf
            n[b, stufe] -= 1
            belegt[b, stufe] -= 1
            weiter = stufe < 2
            n[b[weiter], stufe[weiter] + 1] += 1
            if log is not None and not weiter[0]:
                log["ende"].append(float(t[0]))
        # Bedienbeginne, je Stufe höchstens einer
        for i in (2, 1, 0):
            kann = lebt & (n[:, i] > belegt[:, i]) & (belegt[:, i] < s[i])
            if i < 2:
                kann &= belegt[:, i] < c[i + 1] - n[:, i + 1]
            r = np.flatnonzero(kann)
            if not r.size:
                continue
            frei = np.argmax(np.isinf(ende[r, grenzen[i]:grenzen[i + 1]]), axis=1) + grenzen[i]
            dauer = ziehe(i + 1, ids[r], anzahl[ids[r], i + 1]) / mu[i]
            anzahl[ids[r], i + 1] += 1
            ende[r, frei] = t[r] + dauer
            belegt[r, i] += 1
            if log is not None:
                log["dauer"][i].append(float(dauer[0]))
        if not lebt.all():
            fertig = ~lebt
            out_stunden[ids[fertig]] = stunden[fertig]
            out_abgewiesen[ids[fertig]] = abgewiesen[fertig]
            ids, t, n, belegt, ende, naechste_ankunft, stunden, abgewiesen = (
                x[lebt] for x in (ids, t, n, belegt, ende, naechste_ankunft, stunden, abgewiesen))
    kosten = out_stunden + V.ABWEISUNG * out_abgewiesen
    if protokoll:
        return kosten, out_abgewiesen, log
    return kosten, out_abgewiesen


def simuliere_schichten_crn(s, schicht_ids, seed: int, stueck: int = 5000, **kw):
    """Die Schichten `schicht_ids` der Verteilung s mit gemeinsamen Zufallszahlen (gleiche Ids ergeben für alle Verteilungen dieselben Ströme)."""
    ids = np.asarray(schicht_ids, dtype=np.int64)
    kosten = np.empty(ids.size)
    abgewiesen = np.empty(ids.size, dtype=np.int64)
    for a in range(0, ids.size, stueck):
        teil = ids[a:a + stueck]
        kosten[a:a + stueck], abgewiesen[a:a + stueck] = simuliere_je_zweck(s, stroeme(seed, teil), **kw)
    return kosten, abgewiesen
