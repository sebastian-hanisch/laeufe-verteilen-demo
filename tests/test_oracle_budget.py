"""Orakel gegen die Definition: jeweils ein anderer Rechenweg als im Kern.

* gleich verteilt: die exakte PCS gegen ein eigenes Integral mit scipy-Quadratur und gegen Nachspielen;
* KG: der Wert gegen die Definition (erwarteter Zuwachs des größten Posterior-Mittels), numerisch integriert; Ψ gegen die t-Verteilung aus scipy;
* OCBA, KG, Sequential Halving: naive Schleifenfassungen (eine Wiederholung, eine Zuteilung nach der anderen) auf denselben Beobachtungen;
* OCBA-Anteile: die Gleichungen, die sie erfüllen müssen;
* Top-Two: die Zuteilungsanteile gegen Russos Formel mit numerisch integrierten Wahrscheinlichkeiten „ist die beste“;
* Student-Ziehungen gegen die Verteilungsfunktion aus scipy."""

import math

import numpy as np
import pytest
from conftest import FeldQuelle
from scipy import integrate, stats

import lfv_aufgaben as A
import lfv_core as K
import lfv_halving as H
import lfv_los as L
import lfv_ocba as O
import lfv_regeln as G

NORM = stats.norm()


# --- gleich verteilt ------------------------------------------------------------------------------------------------------------------------

def pcs_quad(mu, sigma, n):
    b = int(np.argmax(mu))

    def f(z):
        x = mu[b] + sigma[b] / math.sqrt(n) * z
        p = NORM.pdf(z)
        for i in range(len(mu)):
            if i != b:
                p *= NORM.cdf((x - mu[i]) * math.sqrt(n) / sigma[i])
        return p

    return integrate.quad(f, -12, 12, epsabs=1e-12, epsrel=1e-12, limit=200)[0]


@pytest.mark.parametrize("seed", range(8))
def test_exakte_pcs_gleich_verteilt_gegen_scipy_quadratur(seed):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(2, 12))
    mu = rng.normal(0, 0.6, k)
    sigma = rng.uniform(0.4, 2.5, k)
    n = int(rng.integers(2, 200))
    assert K.pcs_gleich_exakt(mu, sigma, n) == pytest.approx(pcs_quad(mu, sigma, n), abs=2e-7)


def test_gleich_verteilt_nachgespielt_trifft_das_integral():
    mu, sigma = A.aufgabe("laut", 5, 1, 3)
    q = A.FormQuelle(mu, sigma, 3)
    erg = G.gleich_lauf(q, 40000, 5, 150, seed=3)
    richtig = K.kennzahlen(mu, erg.wahl)[0]
    exakt = K.pcs_gleich_exakt(mu[0], sigma[0], 30)
    assert abs(richtig.mean() - exakt) < 4 * math.sqrt(exakt * (1 - exakt) / 40000)


# --- OCBA ----------------------------------------------------------------------------------------------------------------------------------

def test_ocba_anteile_erfuellen_ihre_gleichungen():
    rng = np.random.default_rng(7)
    for _ in range(200):
        k = int(rng.integers(2, 9))
        mittel = rng.normal(0, 1, k)
        var = rng.uniform(0.1, 4, k)
        b = int(np.argmax(mittel))
        a = O.ocba_anteile(mittel[None, :], var[None, :], np.array([b]))[0]
        assert a.sum() == pytest.approx(1.0)
        andere = [i for i in range(k) if i != b]
        verhaeltnis = [a[i] * (mittel[b] - mittel[i]) ** 2 / var[i] for i in andere]
        assert np.allclose(verhaeltnis, verhaeltnis[0], rtol=1e-9)
        assert a[b] ** 2 / var[b] == pytest.approx(sum(a[i] ** 2 / var[i] for i in andere), rel=1e-9)


def ocba_schleife(x, k, T, n0, gepoolt):
    """OCBA wortweise, eine Variante nach der anderen."""
    daten = [list(x[i, :n0]) for i in range(k)]
    folge = []
    for t in range(k * n0, T):
        mittel = [sum(d) / len(d) for d in daten]
        quadrate = [sum((v - m) ** 2 for v in d) for d, m in zip(daten, mittel)]
        if gepoolt:
            s = max(sum(quadrate) / (t - k), 1e-12)
            var = [s] * k
        else:
            var = [max(q / (len(d) - 1), 1e-12) for q, d in zip(quadrate, daten)]
        b = max(range(k), key=lambda i: mittel[i])
        anteil = [0.0] * k
        for i in range(k):
            if i != b:
                anteil[i] = var[i] / max(mittel[b] - mittel[i], 1e-12) ** 2
        anteil[b] = math.sqrt(var[b]) * math.sqrt(sum(anteil[i] ** 2 / var[i] for i in range(k) if i != b))
        gesamt = sum(anteil)
        fehl = [max(anteil[i] / gesamt * (t + 1) - len(daten[i]), 0.0) for i in range(k)]
        wahl = max(range(k), key=lambda i: fehl[i])
        daten[wahl].append(x[wahl, len(daten[wahl])])
        folge.append(wahl)
    mittel = [sum(d) / len(d) for d in daten]
    return folge, [len(d) for d in daten], max(range(k), key=lambda i: mittel[i])


@pytest.mark.parametrize("gepoolt", [False, True])
@pytest.mark.parametrize("seed", range(6))
def test_ocba_gegen_schleife(seed, gepoolt):
    rng = np.random.default_rng(100 + seed)
    k, T, n0 = int(rng.integers(3, 7)), 90, int(rng.integers(2, 6))
    x = rng.normal(rng.normal(0, 0.7, k)[:, None], rng.uniform(0.5, 2, k)[:, None], (k, T))
    folge, n, wahl = ocba_schleife(x, k, T, n0, gepoolt)
    erg = O.ocba_lauf(FeldQuelle(x[None]), 1, k, T, n0=n0, var="gepoolt" if gepoolt else "eigen", spur=True)
    assert [int(np.argmax(s["zu"])) for s in erg.spur] == folge
    assert erg.n[0].tolist() == n and int(erg.wahl[0]) == wahl


def zuteilen_schleife(anteile, n, delta):
    """Die Zuteilregel für beliebige Schrittweiten ohne Arrays (ohne Gleichstände)."""
    soll = [a * (sum(n) + delta) for a in anteile]
    fehl = [max(s - m, 0.0) for s, m in zip(soll, n)]
    quote = [f * delta / sum(fehl) for f in fehl]
    zu = [int(math.floor(q)) for q in quote]
    reihe = sorted(range(len(n)), key=lambda i: -(quote[i] - zu[i]))
    for i in reihe[:delta - sum(zu)]:
        zu[i] += 1
    return zu


def test_ocba_zuteilen_beliebige_schrittweite_gegen_schleife():
    rng = np.random.default_rng(11)
    los = L.starts(1, L.ZWECK_GLEICHSTAND, np.arange(1))
    for _ in range(800):
        k = int(rng.integers(2, 12))
        mittel, var = rng.normal(0, 1, k), rng.uniform(0.1, 3, k)
        n = rng.integers(2, 60, k)
        delta = int(rng.integers(2, 40))
        a = O.ocba_anteile(mittel[None], var[None], np.array([int(np.argmax(mittel))]))
        zu = O.ocba_zuteilen(a, n[None], delta, los, 3)[0]
        assert zu.sum() == delta and zu.min() >= 0
        assert zu.tolist() == zuteilen_schleife(a[0].tolist(), n.tolist(), delta)


def test_schrittweite_eins_ist_die_am_staerksten_unterversorgte_variante():
    rng = np.random.default_rng(12)
    los = L.starts(2, L.ZWECK_GLEICHSTAND, np.arange(1))
    for _ in range(3000):
        k = int(rng.integers(2, 10))
        mittel, var = rng.normal(0, 1, k), rng.uniform(0.1, 3, k)
        n = rng.integers(2, 60, k)
        a = O.ocba_anteile(mittel[None], var[None], np.array([int(np.argmax(mittel))]))
        zu = O.ocba_zuteilen(a, n[None], 1, los, 0)[0]
        fehl = a[0] * (n.sum() + 1) - n
        assert int(np.argmax(zu)) == int(np.argmax(fehl)) and zu.sum() == 1
        assert zu.tolist() == zuteilen_schleife(a[0].tolist(), n.tolist(), 1)


def test_ocba_blockweise_momente_gegen_direkte_rechnung():
    rng = np.random.default_rng(13)
    x = rng.normal(0, 1, (4, 5, 200))
    erg = O.ocba_lauf(FeldQuelle(x), 4, 5, 200, n0=4, delta=17)
    assert (erg.n.sum(axis=1) == 200).all()
    for m in range(4):
        for i in range(5):
            d = x[m, i, :erg.n[m, i]]
            assert erg.mittel[m, i] == pytest.approx(d.mean(), abs=1e-12)
            assert erg.m2[m, i] == pytest.approx(((d - d.mean()) ** 2).sum(), rel=1e-9)


# --- Knowledge Gradient ---------------------------------------------------------------------------------------------------------------------

def kg_definition(mittel, x, skala, dichte):
    """E[größtes neues Posterior-Mittel] - größtes altes, wenn nur das Mittel von x sich um skala·Z ändert."""
    andere = max(m for i, m in enumerate(mittel) if i != x)
    knick = (andere - mittel[x]) / skala

    hoch = max(mittel)

    def f(z):
        return (max(mittel[x] + skala * z, andere) - hoch) * dichte(z)

    punkte = sorted({-60.0, 0.0, float(knick), 60.0})
    grenzen = [-np.inf] + punkte + [np.inf]
    return sum(integrate.quad(f, a, b, limit=400, epsabs=1e-13, epsrel=1e-10)[0] for a, b in zip(grenzen, grenzen[1:]))


@pytest.mark.parametrize("student", [False, True])
def test_kg_wert_gegen_die_definition(student):
    rng = np.random.default_rng(21 + student)
    for _ in range(25):
        k = int(rng.integers(2, 6))
        mittel = rng.normal(0, 0.5, k)
        var = rng.uniform(0.3, 3, k)
        n = rng.integers(4, 30, k)
        werte = np.exp(G.kg_logwerte(mittel[None], var[None], n[None], student)[0])
        for x in range(k):
            skala = math.sqrt(var[x] / (n[x] * (n[x] + 1)))
            dichte = stats.t(n[x] - 1).pdf if student else NORM.pdf
            assert werte[x] == pytest.approx(kg_definition(mittel, x, skala, dichte), rel=1e-5, abs=1e-9)


@pytest.mark.parametrize("nu", [2, 3, 7, 29])
@pytest.mark.parametrize("z", [0.0, 0.4, 1.7, 6.0])
def test_psi_gegen_scipy_t(nu, z):
    # Substitution t = z + u/(1-u): auch der langsam fallende Tail bei wenigen Freiheitsgraden wird getroffen
    def g(u):
        y = u / (1 - u)
        return y * stats.t.pdf(z + y, nu) / (1 - u) ** 2

    soll = integrate.quad(g, 0, 1, limit=400)[0]
    assert float(G.psi_student(nu, z)) == pytest.approx(soll, rel=1e-6)


def test_log_psi_fuer_sehr_kleine_werte():
    """Unterhalb der Umschaltgrenze rechnet die Entwicklung; an Stellen kurz davor stimmt sie mit der direkten Rechnung in Logarithmen überein."""
    for nu, z in [(300, 30.0), (60, 400.0), (1000, 34.0)]:
        # direkte Integration des Verhältnisses Ψ/φ_ν(z) in Logarithmen
        verh = integrate.quad(lambda y: y * math.exp(float(G.log_t_dichte(z + y, nu) - G.log_t_dichte(z, nu))), 0, np.inf, limit=400)[0]
        soll = float(G.log_t_dichte(z, nu)) + math.log(verh)
        v, x = np.array([nu], float), np.array([z])
        entwicklung = float((G.log_t_dichte(x, v) + np.log(v + x * x) + np.log(1.0 / (v * (v - 1)) + 1.0 / ((v + 2) * x * x)))[0])
        assert entwicklung == pytest.approx(soll, abs=0.02)
    assert np.isfinite(G.log_psi_student(5000, 1e5)).all()
    assert float(G.log_f_normal(np.array([40.0]))[0]) == pytest.approx(float(stats.norm.logpdf(40.0)) - 2 * math.log(40.0), abs=0.01)


def kg_schleife(x, k, T, n0, fassung, kern):
    daten = [list(x[i, :n0]) for i in range(k)]
    folge = []
    for t in range(k * n0, T):
        mittel = [sum(d) / len(d) for d in daten]
        quad = [sum((v - m) ** 2 for v in d) for d, m in zip(daten, mittel)]
        werte = []
        for i in range(k):
            n = len(daten[i])
            var = sum(quad) / (t - k) if fassung == "gepoolt" else quad[i] / (n - 1)
            skala = math.sqrt(var / (n * (n + 1)))
            z = abs(mittel[i] - max(mittel[j] for j in range(k) if j != i)) / skala
            if fassung == "student":
                nu = n - 1
                psi = (nu + z * z) / (nu - 1) * stats.t.pdf(z, nu) - z * stats.t.sf(z, nu)
            else:
                psi = NORM.pdf(z) - z * NORM.sf(z)
            werte.append(skala * psi)
        # bei gepoolter Varianz haben Beste und Zweite mit gleichem n exakt denselben Wert: dann darf das Los des Kerns entscheiden
        gleichauf = [i for i in range(k) if werte[i] >= max(werte) * (1 - 1e-9)]
        wahl = kern[len(folge)]
        assert wahl in gleichauf, (t, werte, wahl)
        daten[wahl].append(x[wahl, len(daten[wahl])])
        folge.append(wahl)
    return folge, [len(d) for d in daten]


@pytest.mark.parametrize("fassung", ["student", "eingesetzt", "gepoolt"])
@pytest.mark.parametrize("seed", range(4))
def test_kg_gegen_schleife(seed, fassung):
    rng = np.random.default_rng(300 + seed)
    k, T, n0 = int(rng.integers(3, 6)), 60, int(rng.integers(3, 6))
    x = rng.normal(rng.normal(0, 0.5, k)[:, None], rng.uniform(0.7, 1.5, k)[:, None], (k, T))
    erg = G.sequentiell_lauf(FeldQuelle(x[None]), 1, k, T, "kg", fassung, n0, spur=True)
    kern = [int(np.argmax(s["zu"])) for s in erg.spur]
    folge, n = kg_schleife(x, k, T, n0, fassung, kern)
    assert kern == folge and erg.n[0].tolist() == n


def test_kg_auffrischen_gleich_vollstaendige_neurechnung():
    """Das teilweise Neurechnen der KG-Werte liefert in jedem Schritt dieselben Werte wie das Rechnen von Grund auf."""
    mu, sigma = A.aufgabe("gestreut", 8, 60, 5)
    q = A.FormQuelle(mu, sigma, 5)
    for fassung in ("student", "eingesetzt"):
        schnell = G.sequentiell_lauf(q, 60, 8, 240, "kg", fassung, 5, seed=5)
        alt = G._kg_auffrischen
        try:
            def alles(werte, mittel, var, n, student, geaendert):
                werte[:] = G.kg_logwerte(mittel, var, n, student)

            G._kg_auffrischen = alles
            voll = G.sequentiell_lauf(q, 60, 8, 240, "kg", fassung, 5, seed=5)
        finally:
            G._kg_auffrischen = alt
        assert np.array_equal(schnell.n, voll.n) and np.array_equal(schnell.wahl, voll.wahl)


# --- Sequential Halving ---------------------------------------------------------------------------------------------------------------------

def halving_schleife(x, k, T, alle, n0):
    runden = math.ceil(math.log2(k))
    daten = [list(x[i, :n0]) for i in range(k)]
    dabei = list(range(k))
    verbraucht = 0
    for r in range(runden):
        s = len(dabei)
        t = (T - k * n0) // (s * runden) if r < runden - 1 else (T - k * n0 - verbraucht) // s
        punkte = {}
        for i in dabei:
            neu = list(x[i, len(daten[i]):len(daten[i]) + t])
            daten[i] += neu
            basis = daten[i] if alle else neu
            punkte[i] = sum(basis) / len(basis)
        verbraucht += s * t
        dabei = sorted(dabei, key=lambda i: -punkte[i])[:math.ceil(s / 2)]
    return dabei[0], [len(d) for d in daten]


@pytest.mark.parametrize("alle,n0", [(False, 0), (True, 0), (True, 3)])
@pytest.mark.parametrize("k", [2, 3, 5, 10, 15, 17])
def test_halving_gegen_schleife(k, alle, n0):
    rng = np.random.default_rng(400 + k)
    T = 20 * k
    x = rng.normal(rng.normal(0, 0.5, k)[:, None], 1.0, (3, k, T))
    erg = H.halving_lauf(FeldQuelle(x), 3, k, T, alle=alle, n0=n0)
    for m in range(3):
        wahl, n = halving_schleife(x[m], k, T, alle, n0)
        assert int(erg.wahl[m]) == wahl and erg.n[m].tolist() == n
    assert erg.n.sum(axis=1).max() <= T


def halving_ueber_rundenmittel(rng, mu, k, tk, M):
    """Sequential Halving je Runde bei normalen Läufen mit Streuung 1, ohne einzelne Läufe: das Mittel von t neuen Läufen ist N(mu, 1/t),
    und die Runden sind unabhängig. numpy-Zufall, eigener Rundenplan."""
    T = k * tk
    runden = math.ceil(math.log2(k))
    dabei = np.tile(np.arange(k), (M, 1))
    s, verbraucht = k, 0
    for r in range(runden):
        t = T // (s * runden) if r < runden - 1 else (T - verbraucht) // s
        x = mu[dabei] + rng.standard_normal((M, s)) / math.sqrt(t)
        verbraucht += s * t
        s = math.ceil(s / 2)
        dabei = np.take_along_axis(dabei, np.argsort(-x, axis=1)[:, :s], 1)
    return float(np.mean(dabei[:, 0] == int(np.argmax(mu))))


@pytest.mark.parametrize("lage,tk", [("unguenstig", 30), ("treppe", 30), ("treppe", 100)])
def test_halving_gegen_rundenmittel_und_hinter_gleich_verteilt_bei_fuenf_varianten(lage, tk):
    M = 100_000
    mu, sigma = A.aufgabe(lage, 5, 1, 3)
    rng = np.random.default_rng(17)
    ref = halving_ueber_rundenmittel(rng, mu[0], 5, tk, M)
    erg = H.halving_lauf(A.FormQuelle(mu, sigma, 3), 20000, 5, 5 * tk, seed=3)
    ist = float(np.mean(erg.wahl == 0))
    assert abs(ist - ref) < 4 * math.sqrt(ref * (1 - ref) * (1 / 20000 + 1 / M)) + 1e-9
    # Vorzeichen: in dieser Rechnung liegt Sequential Halving je Runde hinter der exakten Gleichverteilung
    assert ref < K.pcs_gleich_exakt(mu[0], sigma[0], tk) - 0.004


# --- Top-Two --------------------------------------------------------------------------------------------------------------------------------

def beste_wahrscheinlichkeiten(mittel, skala, vert):
    """α_i = P(Ziehung i ist die größte), numerisch integriert; `vert[i]` ist die Standardverteilung der Variante i."""
    k = len(mittel)
    aus = []
    for i in range(k):
        def f(x, i=i):
            p = vert[i].pdf((x - mittel[i]) / skala[i]) / skala[i]
            for j in range(k):
                if j != i:
                    p *= vert[j].cdf((x - mittel[j]) / skala[j])
            return p

        aus.append(integrate.quad(f, -np.inf, np.inf, limit=400)[0])
    return np.array(aus)


def russo_anteile(alpha, beta=0.5):
    k = len(alpha)
    return np.array([alpha[i] * (beta + (1 - beta) * sum(alpha[j] / (1 - alpha[j]) for j in range(k) if j != i)) for i in range(k)])


@pytest.mark.parametrize("fassung", ["t", "normal"])
def test_toptwo_anteile_gegen_russos_formel(fassung):
    mittel = np.array([0.3, 0.0, -0.1, -0.5])
    var = np.array([1.0, 2.0, 0.7, 1.5])
    n = np.array([6, 5, 9, 4])
    vert = [stats.t(m - 1) if fassung == "t" else NORM for m in n]
    alpha = beste_wahrscheinlichkeiten(mittel, np.sqrt(var / n), vert)
    assert alpha.sum() == pytest.approx(1.0, abs=1e-6)
    soll = russo_anteile(alpha)
    Z = 200_000
    start = L.starts(9, L.ZWECK_TOPTWO, np.arange(Z))
    wahl, info = G.toptwo_wahl(np.tile(mittel, (Z, 1)), np.tile(var, (Z, 1)), np.tile(n, (Z, 1)), fassung, start, 0)
    ist = np.bincount(wahl, minlength=4) / Z
    assert info["rueckfall"] / Z < 0.002          # in dieser Lage greift die Näherung fast nie
    assert np.all(np.abs(ist - soll) < 4.5 * np.sqrt(soll * (1 - soll) / Z) + 0.001)


def test_rueckfall_bei_zwei_normalen_posterioren_ist_die_andere_variante():
    lw = G.ueberholen_logwahrscheinlichkeit(np.array([[1.0, 0.0, -1.0]]), np.array([[0.04, 0.09, 0.16]]), np.array([[9, 9, 9]]), np.array([0]), False)[0]
    assert lw[0] == -np.inf
    assert lw[1] == pytest.approx(math.log(NORM.cdf(-1.0 / math.sqrt(0.13))))
    assert lw[2] == pytest.approx(math.log(NORM.cdf(-2.0 / math.sqrt(0.20))))


def test_ziehe_proportional_trifft_die_gewichte():
    u = (np.arange(100_000) + 0.5) / 100_000
    lw = np.tile(np.log(np.array([0.2, 1e-300, 0.5, 0.3])), (u.size, 1))
    lw[:, 1] = -np.inf
    anteil = np.bincount(G.ziehe_proportional(lw, u), minlength=4) / u.size
    assert np.allclose(anteil, [0.2, 0.0, 0.5, 0.3], atol=1e-4)


@pytest.mark.parametrize("nu", [1, 2, 4, 19])
def test_student_ziehungen_gegen_scipy(nu):
    u = L.zahlen(L.starts(5, 99, np.arange(1)), 0, 400_000)[0].reshape(-1, 2)
    x = G.t_ziehungen(u[:, 0], u[:, 1], float(nu))
    for q in (0.05, 0.25, 0.5, 0.75, 0.95, 0.99):
        assert np.mean(x <= stats.t.ppf(q, nu)) == pytest.approx(q, abs=0.004)


def test_normalziehungen_gegen_scipy():
    u = L.zahlen(L.starts(6, 99, np.arange(1)), 0, 400_000)[0].reshape(-1, 2)
    x = G.t_ziehungen(u[:, 0], u[:, 1])
    for q in (0.05, 0.25, 0.5, 0.75, 0.95):
        assert np.mean(x <= NORM.ppf(q)) == pytest.approx(q, abs=0.004)
