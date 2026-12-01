"""OCBA (Optimal Computing Budget Allocation): die nächsten Läufe nach Abstand zur Besten und Streuung verteilen.

Original dieses Moduls: `laeufe-verteilen-demo`. Eine Kopie ersetzt nur das Präfix.

Regel (Anteile nach Hong, Fan und Luo, „Review on ranking and selection“, Verfahren 4):
* b = Variante mit dem größten Stichprobenmittel (Gleichstand: Los), d_i = max(Mittel_b - Mittel_i, 1e-12).
* Anteil n_i proportional zu S_i² / d_i² für i ≠ b; n_b = S_b · Wurzel(Σ_{i≠b} n_i² / S_i²).
* Zuteilen: Soll für „bisherige Läufe + Δ“ nach diesen Anteilen; die Fehlmengen max(Soll - Ist, 0) werden anteilig auf Δ gelegt, abgerundet, der Rest geht an die
  größten Bruchteile (Gleichstand: Los). Das Stufenbudget Δ wird eingehalten; bei Δ = 1 geht der Lauf an die am stärksten unterversorgte Variante.
Die Anteilsformel stammt aus einer Näherung der Wahrscheinlichkeit der richtigen Wahl mit bekannten Mitteln und Streuungen; mit geschätzten Werten ist OCBA eine
Heuristik ohne Zusage.

Alle Funktionen maximieren und rechnen über M Wiederholungen gleichzeitig (Arrays der Form (M, k))."""

from dataclasses import dataclass

import numpy as np

import lfv_los as L
import lfv_quellen as Q

VAR_BODEN = 1e-12      # kleinste Varianz, mit der gerechnet wird
ABSTAND_BODEN = 1e-12  # kleinster Abstand zur Besten


# --- Varianzen ------------------------------------------------------------------------------------------------------------------------------

def varianz_eigen(m2, n) -> np.ndarray:
    """Stichprobenvarianz je Variante (Teiler n - 1) aus den Quadratsummen m2 um das eigene Mittel, nach unten auf 1e-12 begrenzt."""
    return np.maximum(np.asarray(m2, dtype=np.float64) / np.maximum(np.asarray(n) - 1, 1), VAR_BODEN)


def varianz_gepoolt(m2, n) -> np.ndarray:
    """Eine gemeinsame Varianz je Wiederholung: Σ m2 / (Σ n - k), für alle Varianten gleich. Setzt gleiche Streuungen voraus."""
    m2 = np.atleast_2d(np.asarray(m2, dtype=np.float64))
    n = np.atleast_2d(np.asarray(n))
    s = m2.sum(axis=1) / np.maximum(n.sum(axis=1) - m2.shape[1], 1)
    return np.repeat(np.maximum(s, VAR_BODEN)[:, None], m2.shape[1], axis=1)


def momente_zusammen(n_a, mittel_a, m2_a, n_b, mittel_b, m2_b):
    """Zwei Teilstichproben zusammenlegen (Formel von Chan, Golub und LeVeque): gibt (n, mittel, m2) zurück."""
    n = n_a + n_b
    d = mittel_b - mittel_a
    anteil = n_b / np.maximum(n, 1)
    return n, mittel_a + d * anteil, m2_a + m2_b + d * d * n_a * anteil


# --- die Regel ------------------------------------------------------------------------------------------------------------------------------

def ocba_anteile(mittel, var, beste) -> np.ndarray:
    """Sollanteile (Summe 1 je Zeile) zu den Stichprobenmitteln, Varianzen und dem Index der Besten je Zeile."""
    mittel = np.atleast_2d(np.asarray(mittel, dtype=np.float64))
    var = np.broadcast_to(np.asarray(var, dtype=np.float64), mittel.shape)
    beste = np.broadcast_to(np.asarray(beste), (mittel.shape[0],))
    zeile = np.arange(mittel.shape[0])
    d = np.maximum(mittel[zeile, beste][:, None] - mittel, ABSTAND_BODEN)
    r = var / (d * d)
    r[zeile, beste] = 0.0
    r /= r.max(axis=1, keepdims=True)      # nur ein gemeinsamer Maßstab je Zeile (verhindert Überlauf)
    r[zeile, beste] = np.sqrt(var[zeile, beste]) * np.sqrt(np.sum(r * r / var, axis=1))
    return r / r.sum(axis=1, keepdims=True)


def ocba_fehlmengen(anteile, n, delta: int) -> np.ndarray:
    """max(Soll - Ist, 0) je Variante; das Soll gilt für die bisherigen Läufe der Zeile plus `delta`."""
    n = np.atleast_2d(np.asarray(n))
    soll = anteile * (n.sum(axis=1) + delta)[:, None]
    return np.maximum(soll - n, 0.0)


def ocba_zuteilen(anteile, n, delta: int, los_start, schritt: int) -> np.ndarray:
    """Verteilt genau `delta` neue Läufe je Zeile (ganzzahlig, Form (M, k)). `los_start` und `schritt` bestimmen das Los bei Gleichständen."""
    fehl = ocba_fehlmengen(anteile, n, delta)
    M, k = fehl.shape
    zu = np.zeros((M, k), dtype=np.int64)
    if delta == 1:
        zu[np.arange(M), L.argmax_los(fehl, los_start, schritt)] = 1
        return zu
    quote = fehl * (delta / fehl.sum(axis=1))[:, None]
    zu = np.floor(quote).astype(np.int64)
    rest = delta - zu.sum(axis=1)
    bruch = quote - zu
    u = L.zahlen(los_start, schritt * k, k)
    ordnung = np.lexsort((u, -bruch), axis=1)
    rang = np.empty((M, k), dtype=np.int64)
    np.put_along_axis(rang, ordnung, np.broadcast_to(np.arange(k), (M, k)), axis=1)
    return zu + (rang < rest[:, None])


# --- der Lauf -------------------------------------------------------------------------------------------------------------------------------

@dataclass
class OCBAErgebnis:
    wahl: np.ndarray        # (M,) gewählte Variante
    n: np.ndarray           # (M, k) Läufe je Variante
    mittel: np.ndarray      # (M, k)
    m2: np.ndarray          # (M, k) Quadratsummen um das Mittel
    spur: list | None       # nur bei M = 1 mit spur=True

    @property
    def laeufe(self):
        return self.n.sum(axis=1)


def anlauf(q, wdh, k: int, n0: int):
    """Erste Stufe: n0 Läufe je Variante. Gibt (n, mittel, m2) der Form (len(wdh), k) zurück."""
    M = len(wdh)
    x = Q.block(q, wdh, k, 0, n0)
    mittel = x.mean(axis=2)
    m2 = ((x - mittel[:, :, None]) ** 2).sum(axis=2)
    return np.full((M, k), n0, dtype=np.int64), mittel, m2


def ziehe_block(q, wdh, n, zu):
    """Zieht je Zelle (Wiederholung, Variante) die Läufe n .. n+zu-1 und gibt (anzahl, mittel, m2) dieser neuen Läufe zurück (Form (M, k))."""
    M, k = zu.shape
    zeile, var = np.nonzero(zu)
    anzahl = zu[zeile, var]
    zelle = np.repeat(np.arange(zeile.size), anzahl)
    versatz = np.arange(zelle.size) - np.repeat(np.cumsum(anzahl) - anzahl, anzahl)
    x = Q.werte(q, wdh[zeile][zelle], var[zelle], n[zeile, var][zelle] + versatz)
    mw = np.bincount(zelle, weights=x, minlength=zeile.size) / anzahl
    quad = np.bincount(zelle, weights=(x - mw[zelle]) ** 2, minlength=zeile.size)
    mittel = np.zeros((M, k))
    m2 = np.zeros((M, k))
    mittel[zeile, var] = mw
    m2[zeile, var] = quad
    return zu.copy(), mittel, m2


def ocba_lauf(q, M: int, k: int, T: int, n0: int = 5, delta: int = 1, var: str = "eigen", seed: int = 0, wdh0: int = 0, spur: bool = False) -> OCBAErgebnis:
    """OCBA über M Wiederholungen: n0 Läufe je Variante, dann in Schritten zu `delta` Läufen, bis T Läufe verbraucht sind.
    `var`: "eigen" (Stichprobenvarianz je Variante) oder "gepoolt" (eine gemeinsame Varianz)."""
    if n0 < 2 or k * n0 > T or delta < 1 or var not in ("eigen", "gepoolt"):
        raise ValueError("OCBA braucht n0 >= 2, k*n0 <= T, delta >= 1 und var 'eigen' oder 'gepoolt'")
    if spur and M != 1:
        raise ValueError("eine Spur gibt es nur für M = 1")
    wdh = np.arange(wdh0, wdh0 + M, dtype=np.int64)
    zeile = np.arange(M)
    los = L.starts(seed, L.ZWECK_GLEICHSTAND, wdh)
    n, mittel, m2 = anlauf(q, wdh, k, n0)
    quell_start = np.broadcast_to(q.starts(wdh[:, None], np.arange(k)[None, :]), (M, k))
    schritte = [] if spur else None
    t, s = k * n0, 0
    while t < T:
        d = min(delta, T - t)
        v = varianz_gepoolt(m2, n) if var == "gepoolt" else varianz_eigen(m2, n)
        beste = L.argmax_los(mittel, los, 3 * s)
        anteile = ocba_anteile(mittel, v, beste)
        zu = ocba_zuteilen(anteile, n, d, los, 3 * s + 1)
        if spur:
            schritte.append({"t": t, "n": n[0].copy(), "mittel": mittel[0].copy(), "zu": zu[0].copy(), "beste": int(beste[0]),
                             "anteile": anteile[0].copy(), "fehlmenge": ocba_fehlmengen(anteile, n, d)[0].copy(), "var": v[0].copy()})
        if d == 1:
            wahl = np.argmax(zu, axis=1)
            j = n[zeile, wahl]
            x = q.aus_start(quell_start[zeile, wahl], wahl, j, wdh)
            n1 = j + 1
            dif = x - mittel[zeile, wahl]
            neu = mittel[zeile, wahl] + dif / n1
            m2[zeile, wahl] += dif * (x - neu)
            mittel[zeile, wahl] = neu
            n[zeile, wahl] = n1
        else:
            n_neu, mw_neu, m2_neu = ziehe_block(q, wdh, n, zu)
            n, mittel, m2 = momente_zusammen(n, mittel, m2, n_neu, mw_neu, m2_neu)
        t += d
        s += 1
    wahl = L.argmax_los(mittel, los, 3 * s + 2)
    return OCBAErgebnis(wahl, n, mittel, m2, schritte)
