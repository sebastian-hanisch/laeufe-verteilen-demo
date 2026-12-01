"""Die übrigen Budgetregeln: gleich verteilt, Knowledge Gradient (KG) und Top-Two.

* **Gleich verteilt:** jede Variante T // k Läufe, der Rest geht an zufällig gewählte Varianten.
* **Knowledge Gradient** (Frazier, Powell und Dayanik 2008): der nächste Lauf geht an die Variante, bei der ein einzelner Lauf den erwarteten Wert der Wahl am meisten hebt.
  Bei bekannter Varianz σ² ist dieser Wert σ̃·f(-|ζ|) mit σ̃² = σ²/(n(n+1)), ζ = (Mittel_x - größtes anderes Mittel)/σ̃ und f(z) = zΦ(z) + φ(z).
  Fassungen: „Student“ (unbekannte Varianz, n ≥ 3, Funktion Ψ_ν(z) = E[max(T - z, 0)] mit T Student-verteilt mit ν = n - 1 Freiheitsgraden), „eingesetzt“ (die
  Stichprobenvarianz steht in der Formel für bekannte Varianz) und „gepoolt“ (eine gemeinsame Varianz, ebenfalls in der Formel für bekannte Varianz).
  Die Sätze der Originalarbeit gelten nur für bekannte Varianz.
* **Top-Two** (nach Russo, „Simple Bayesian algorithms for best arm identification“): aus der Posterior jeder Variante wird ein Wert gezogen, I ist die Variante mit dem größten Wert.
  Mit Wahrscheinlichkeit β = 1/2 bekommt I den Lauf; sonst wird neu gezogen, bis eine andere Variante J vorn liegt. Nach 16 Neuziehungen ohne Erfolg wird J mit
  Wahrscheinlichkeit proportional zu P(Wert_J > Wert_I) gezogen (eine Näherung der Regel). Fassungen: „t“ (t-Posterior), „normal“ (Normal-Posterior mit
  eingesetzter Varianz), „gepoolt“ (Normal-Posterior mit gemeinsamer Varianz). Russos Aussagen gelten für andere Annahmen als eine geschätzte Varianz.

Alle Funktionen maximieren und rechnen über M Wiederholungen gleichzeitig (Arrays der Form (M, k))."""

from dataclasses import dataclass

import numpy as np
from scipy.special import erfcx, gammaln, log_ndtr, stdtr

import lfv_los as L
import lfv_ocba as O
import lfv_quellen as Q

BETA = 0.5
BLOECKE = (1, 1, 1, 1, 2, 2, 4, 4)       # Neuziehungen in wachsenden Blöcken, zusammen 16
NEUZIEHUNGEN = sum(BLOECKE)
KG_FASSUNGEN = ("student", "eingesetzt", "gepoolt")
TT_FASSUNGEN = ("t", "normal", "gepoolt")
_TINY = 1e-250


# --- gleich verteilt ------------------------------------------------------------------------------------------------------------------------

def gleich_zuteilen(k: int, T: int, los_start) -> np.ndarray:
    """T Läufe auf k Varianten: je T // k, den Rest per Los an verschiedene Varianten (Form (len(los_start), k))."""
    basis, rest = divmod(T, k)
    los_start = np.atleast_1d(los_start)
    n = np.full((los_start.size, k), basis, dtype=np.int64)
    if rest:
        u = L.zahlen(los_start, 0, k)
        ordnung = np.argsort(u, axis=1)[:, :rest]
        np.put_along_axis(n, ordnung, basis + 1, axis=1)
    return n


@dataclass
class Ergebnis:
    wahl: np.ndarray            # (M,)
    n: np.ndarray               # (M, k)
    mittel: np.ndarray          # (M, k)
    m2: np.ndarray | None
    spur: list | None
    rueckfall: int = 0          # Top-Two: so oft griff die Näherung nach 16 Neuziehungen
    entscheidungen: int = 0     # Top-Two: so oft wurde ein Herausforderer gesucht

    @property
    def laeufe(self):
        return self.n.sum(axis=1)


def gleich_lauf(q, M: int, k: int, T: int, seed: int = 0, wdh0: int = 0) -> Ergebnis:
    """Gleich verteiltes Budget; gewählt wird das größte Mittel (Gleichstand: Los)."""
    if T < k:
        raise ValueError("jede Variante braucht mindestens einen Lauf")
    wdh = np.arange(wdh0, wdh0 + M, dtype=np.int64)
    n = gleich_zuteilen(k, T, L.starts(seed, L.ZWECK_REST, wdh))
    zeile = np.repeat(np.arange(M), k)
    var = np.tile(np.arange(k), M)
    mittel = Q.summen(q, wdh[zeile], var, 0, n.ravel()).reshape(M, k) / n
    wahl = L.argmax_los(mittel, L.starts(seed, L.ZWECK_GLEICHSTAND, wdh), 0)
    return Ergebnis(wahl, n, mittel, None, None)


# --- Knowledge Gradient ---------------------------------------------------------------------------------------------------------------------

def log_f_normal(z) -> np.ndarray:
    """log f(-z) = log(φ(z) - z·Φ(-z)) für z >= 0, auch für große z ohne Auslöschung."""
    z = np.asarray(z, dtype=np.float64)
    aus = np.empty_like(z)
    klein = z < 30.0
    a = z[klein]
    aus[klein] = -0.5 * a * a - 0.5 * np.log(2 * np.pi) + np.log1p(-a * np.sqrt(np.pi / 2) * erfcx(a / np.sqrt(2)))
    g = z[~klein]
    aus[~klein] = -0.5 * g * g - 0.5 * np.log(2 * np.pi) - 2 * np.log(g) + np.log1p(-3.0 / (g * g))
    return aus


def log_t_dichte(z, nu) -> np.ndarray:
    """Logarithmus der Dichte der Student-Verteilung mit nu Freiheitsgraden."""
    z, nu = np.asarray(z, dtype=np.float64), np.asarray(nu, dtype=np.float64)
    return gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) - (nu + 1) / 2 * np.log1p(z * z / nu)


def psi_student(nu, z) -> np.ndarray:
    """Ψ_ν(z) = E[max(T - z, 0)] = (ν + z²)/(ν - 1)·φ_ν(z) - z·Φ_ν(-z) für ν > 1."""
    nu, z = np.asarray(nu, dtype=np.float64), np.asarray(z, dtype=np.float64)
    return (nu + z * z) / (nu - 1) * np.exp(log_t_dichte(z, nu)) - z * stdtr(nu, -z)


def log_psi_student(nu, z) -> np.ndarray:
    """log Ψ_ν(z) für z >= 0. Ist Ψ kleiner als 1e-250, rechnet eine Entwicklung für große z (der direkte Ausdruck löscht dort aus oder läuft unter)."""
    nu, z = np.broadcast_arrays(np.asarray(nu, dtype=np.float64), np.asarray(z, dtype=np.float64))
    wert = psi_student(nu, z)
    gut = wert > _TINY
    aus = np.empty(wert.shape)
    aus[gut] = np.log(wert[gut])
    if not gut.all():
        v, x = nu[~gut], z[~gut]
        aus[~gut] = log_t_dichte(x, v) + np.log(v + x * x) + np.log(1.0 / (v * (v - 1)) + 1.0 / ((v + 2) * x * x))
    return aus


def kg_andere_maxima(mittel) -> np.ndarray:
    """Je Variante das größte Mittel der anderen Varianten (Form wie `mittel`)."""
    zeile = np.arange(mittel.shape[0])
    beste = np.argmax(mittel, axis=1)
    kopie = mittel.copy()
    kopie[zeile, beste] = -np.inf
    andere = np.repeat(mittel[zeile, beste][:, None], mittel.shape[1], axis=1)
    andere[zeile, beste] = kopie.max(axis=1)
    return andere


def kg_logwerte(mittel, var, n, student: bool) -> np.ndarray:
    """Logarithmus des KG-Werts jeder Variante: log σ̃ + log f(-|ζ|) bzw. log σ̃ + log Ψ_{n-1}(|ζ|)."""
    mittel = np.atleast_2d(np.asarray(mittel, dtype=np.float64))
    n = np.broadcast_to(np.asarray(n), mittel.shape)
    sigma = np.sqrt(np.broadcast_to(var, mittel.shape) / (n * (n + 1.0)))
    z = np.abs(mittel - kg_andere_maxima(mittel)) / sigma
    if student:
        if np.any(n < 3):
            raise ValueError("die Student-Fassung braucht mindestens 3 Läufe je Variante")
        return np.log(sigma) + log_psi_student(n - 1.0, z)
    return np.log(sigma) + log_f_normal(z)


def kg_varianz(m2, n, fassung: str) -> np.ndarray:
    return O.varianz_gepoolt(m2, n) if fassung == "gepoolt" else O.varianz_eigen(m2, n)


# --- Top-Two ------------------------------------------------------------------------------------------------------------------------------

def t_ziehungen(u1, u2, nu=None) -> np.ndarray:
    """Student-verteilte Zahlen mit nu Freiheitsgraden nach der Polarmethode (Bailey 1994); ohne nu standardnormal (Box-Muller).
    u1, u2 gleichverteilt in [0, 1)."""
    w = 1.0 - np.asarray(u1)
    if nu is None:
        r = np.sqrt(-2.0 * np.log(w))
    else:
        nu = np.asarray(nu, dtype=np.float64)
        r = np.sqrt(nu * np.expm1(-2.0 / nu * np.log(w)))
    return r * np.cos(2.0 * np.pi * np.asarray(u2))


def posterior_ziehen(mittel, skala, n, student: bool, start, basis: int, anzahl: int) -> np.ndarray:
    """`anzahl` Ziehungen je Zeile und Variante aus der Posterior: Mittel + Skala·(t_{n-1} bzw. normal). Form (anzahl, Zeilen, k)."""
    Z, k = mittel.shape
    u = L.zahlen(start, basis, 2 * k * anzahl).reshape(Z, anzahl, k, 2).transpose(1, 0, 2, 3)
    nu = (n - 1.0)[None, :, :] if student else None
    return mittel[None, :, :] + skala[None, :, :] * t_ziehungen(u[..., 0], u[..., 1], nu)


def ueberholen_logwahrscheinlichkeit(mittel, s2, n, erste, student: bool) -> np.ndarray:
    """log P(Wert_j > Wert_I) je Variante j (I = `erste` je Zeile, dort -inf). Bei Normal-Posterioren exakt, bei t-Posterioren nach Welch genähert."""
    zeile = np.arange(mittel.shape[0])
    si = s2[zeile, erste][:, None]
    z = (mittel - mittel[zeile, erste][:, None]) / np.sqrt(s2 + si)
    if student:
        ni = n[zeile, erste][:, None]
        df = (s2 + si) ** 2 / (s2 ** 2 / (n - 1) + si ** 2 / (ni - 1))
        lw = np.log(np.maximum(stdtr(df, z), 1e-300))
    else:
        lw = log_ndtr(z)
    lw[zeile, erste] = -np.inf
    return lw


def ziehe_proportional(log_gewichte, u) -> np.ndarray:
    """Je Zeile ein Index mit Wahrscheinlichkeit proportional zu exp(log_gewichte); u gleichverteilt je Zeile."""
    g = np.exp(log_gewichte - log_gewichte.max(axis=1, keepdims=True))
    kum = np.cumsum(g, axis=1)
    return np.argmax(kum > (u * kum[:, -1])[:, None], axis=1)


def toptwo_schrittbreite(k: int) -> int:
    """Zahl der Losstellen, die ein Top-Two-Schritt höchstens braucht."""
    return 2 * k * (NEUZIEHUNGEN + 1) + 2


def toptwo_wahl(mittel, var, n, fassung: str, start, schritt: int, beta: float = BETA):
    """Eine Top-Two-Entscheidung je Zeile. Gibt (gewählte Variante, Info) zurück; Info: erster Zug I, Münze, Zahl der Rückfälle."""
    Z, k = mittel.shape
    student = fassung == "t"
    skala = np.sqrt(var / n)
    basis = schritt * toptwo_schrittbreite(k)
    erste = np.argmax(posterior_ziehen(mittel, skala, n, student, start, basis, 1)[0], axis=1)
    wahl = erste.copy()
    muenze = L.zahlen(start, basis + 2 * k * (NEUZIEHUNGEN + 1), 2)
    offen = np.flatnonzero(muenze[:, 0] >= beta)
    gesucht = offen.size
    gezogen = 1
    for b in BLOECKE:
        if not offen.size:
            break
        a = np.argmax(posterior_ziehen(mittel[offen], skala[offen], n[offen], student, start[offen], basis + 2 * k * gezogen, b), axis=2)
        gut = a != erste[offen][None, :]
        hat = gut.any(axis=0)
        pos = np.argmax(gut, axis=0)
        wahl[offen[hat]] = a[pos[hat], np.flatnonzero(hat)]
        offen = offen[~hat]
        gezogen += b
    if offen.size:
        lw = ueberholen_logwahrscheinlichkeit(mittel[offen], var[offen] / n[offen], n[offen], erste[offen], student)
        wahl[offen] = ziehe_proportional(lw, muenze[offen, 1])
    return wahl, {"erste": erste, "zweiter_gesucht": muenze[:, 0] >= beta, "rueckfall": int(offen.size), "gesucht": int(gesucht)}


def toptwo_varianz(m2, n, fassung: str) -> np.ndarray:
    return O.varianz_gepoolt(m2, n) if fassung == "gepoolt" else O.varianz_eigen(m2, n)


# --- der sequentielle Lauf für KG und Top-Two -------------------------------------------------------------------------------------------------

def sequentiell_lauf(q, M: int, k: int, T: int, regel: str, fassung: str, n0: int, seed: int = 0, wdh0: int = 0, spur: bool = False) -> Ergebnis:
    """KG (`regel="kg"`) oder Top-Two (`regel="toptwo"`): n0 Läufe je Variante, dann ein Lauf je Schritt, bis T Läufe verbraucht sind."""
    if regel not in ("kg", "toptwo") or fassung not in (KG_FASSUNGEN if regel == "kg" else TT_FASSUNGEN):
        raise ValueError("unbekannte Regel oder Fassung")
    if n0 < 2 or k * n0 > T:
        raise ValueError("n0 >= 2 und k*n0 <= T")
    if regel == "kg" and fassung == "student" and n0 < 3:
        raise ValueError("KG in der Student-Fassung braucht n0 >= 3")
    if spur and M != 1:
        raise ValueError("eine Spur gibt es nur für M = 1")
    wdh = np.arange(wdh0, wdh0 + M, dtype=np.int64)
    zeile = np.arange(M)
    los = L.starts(seed, L.ZWECK_GLEICHSTAND, wdh)
    tt_los = L.starts(seed, L.ZWECK_TOPTWO, wdh)
    n, mittel, m2 = O.anlauf(q, wdh, k, n0)
    quell_start = np.broadcast_to(q.starts(wdh[:, None], np.arange(k)[None, :]), (M, k))
    schritte = [] if spur else None
    rueckfall = gesucht = 0
    werte = None
    geaendert = None
    for s, t in enumerate(range(k * n0, T)):
        info = {}
        if regel == "kg":
            var = kg_varianz(m2, n, fassung)
            if werte is None or fassung == "gepoolt":
                werte = kg_logwerte(mittel, var, n, fassung == "student")
            else:
                _kg_auffrischen(werte, mittel, var, n, fassung == "student", geaendert)
            wahl = L.argmax_los(werte, los, 2 * s)
            info = {"kg_logwert": werte[0].copy()} if spur else {}
        else:
            var = toptwo_varianz(m2, n, fassung)
            wahl, info_tt = toptwo_wahl(mittel, var, n, fassung, tt_los, s)
            rueckfall += info_tt["rueckfall"]
            gesucht += info_tt["gesucht"]
            if spur:
                info = {"erste": int(info_tt["erste"][0]), "zweiter_gesucht": bool(info_tt["zweiter_gesucht"][0])}
        if spur:
            schritte.append({"t": t, "n": n[0].copy(), "mittel": mittel[0].copy(), "zu": np.eye(k, dtype=np.int64)[wahl[0]], "var": var[0].copy(), **info})
        vorher_max = mittel.max(axis=1) if regel == "kg" else None
        vorher_beste = np.argmax(mittel, axis=1) if regel == "kg" else None
        j = n[zeile, wahl]
        x = q.aus_start(quell_start[zeile, wahl], wahl, j, wdh)
        dif = x - mittel[zeile, wahl]
        neu = mittel[zeile, wahl] + dif / (j + 1)
        m2[zeile, wahl] += dif * (x - neu)
        mittel[zeile, wahl] = neu
        n[zeile, wahl] = j + 1
        if regel == "kg":
            geaendert = (wahl, vorher_max, vorher_beste)
    return Ergebnis(L.argmax_los(mittel, los, 2 * max(T - k * n0, 0) + 1), n, mittel, m2, schritte, rueckfall, gesucht)


def _kg_auffrischen(werte, mittel, var, n, student: bool, geaendert):
    """Nach einem Lauf an eine Variante je Zeile: nur dort die ganze Zeile neu rechnen, wo sich das größte Mittel oder die Beste geändert hat,
    sonst nur die gemessene Variante und die Beste (deren „größtes anderes Mittel“ das zweitgrößte ist)."""
    wahl, alt_max, alt_beste = geaendert
    neu_beste = np.argmax(mittel, axis=1)
    ganz = (mittel.max(axis=1) != alt_max) | (neu_beste != alt_beste)
    zeilen = np.flatnonzero(ganz)
    if zeilen.size:
        werte[zeilen] = kg_logwerte(mittel[zeilen], var[zeilen], n[zeilen], student)
    rest = np.flatnonzero(~ganz)
    if rest.size:
        andere = kg_andere_maxima(mittel[rest])
        r = np.arange(rest.size)
        for spalte in (wahl[rest], neu_beste[rest]):
            sig = np.sqrt(var[rest, spalte] / (n[rest, spalte] * (n[rest, spalte] + 1.0)))
            z = np.abs(mittel[rest, spalte] - andere[r, spalte]) / sig
            lv = log_psi_student(n[rest, spalte] - 1.0, z) if student else log_f_normal(z)
            werte[rest, spalte] = np.log(sig) + lv

