"""Einheiten des Kerns, jede an einem kleinen Beispiel von Hand."""

import math

import numpy as np
import pytest
from conftest import FeldQuelle

import lfv_aufgaben as A
import lfv_core as K
import lfv_halving as H
import lfv_los as L
import lfv_ocba as O
import lfv_zellen as P
import lfv_quellen as Q
import lfv_regeln as G
import lfv_rng as R


# --- Zufall ----------------------------------------------------------------------------------------------------------------------------------

def test_erster_wert_zum_seed_null_und_sprungformel():
    assert R.SplitMix64(0).next_u64() == 0xE220A8397B1DCDAF
    for seed in (0, 7, 12345):
        s = R.SplitMix64(seed)
        lauf = [s.next_u64() for _ in range(50)]
        assert [int(x) for x in R.u64_bei(seed, np.arange(50))] == lauf


def test_loszahlen_sind_dieselben_wie_im_vektorisierten_splitmix64():
    start = L.starts(3, L.ZWECK_TOPTWO, np.arange(701))
    for basis, anzahl in ((0, 1), (5, 37), (123456, 40)):
        soll = R.uniform_bei(start[:, None], (basis + np.arange(anzahl))[None, :])
        assert np.array_equal(L.zahlen(start, basis, anzahl), soll)
    erster = R.SplitMix64(int(start[7]))
    assert L.zahlen(start[7:8], 0, 3)[0].tolist() == [erster.random() for _ in range(3)]


def test_beobachtung_j_ist_in_jedem_verfahren_dieselbe():
    mu, sigma = A.aufgabe("gestreut", 6, 5, 3)
    q = A.FormQuelle(mu, sigma, 3)
    block = Q.block(q, np.arange(5), 6, 0, 40)
    for m, i, j in [(0, 0, 0), (4, 5, 39), (2, 3, 17)]:
        assert Q.werte(q, m, i, j) == pytest.approx(block[m, i, j], abs=0)
    summe = Q.summen(q, np.array([2]), np.array([3]), 10, 25)[0]
    assert summe == pytest.approx(block[2, 3, 10:25].sum(), rel=1e-12)
    # die Wiederholungen hängen nicht daran, in welchen Blöcken gerechnet wird
    voll = K.lauf(K.Verfahren("ocba", "eigen", 5), q, 5, 6, 150, seed=3)
    einzeln = K.lauf(K.Verfahren("ocba", "eigen", 5), q, 2, 6, 150, seed=3, wdh0=3)
    assert np.array_equal(voll.n[3:], einzeln.n) and np.array_equal(voll.wahl[3:], einzeln.wahl)


@pytest.mark.parametrize("verfahren", ["gleich/-/0", "ocba/eigen/2", "kg/student/3", "toptwo/t/3", "halving/runde/0", "halving/alle/2"])
def test_stueckelung_aendert_nichts(verfahren):
    mu, sigma = A.aufgabe("unguenstig", 5, 1, 4)
    q = A.FormQuelle(mu, sigma, 4)
    v = K.Verfahren.aus(verfahren)
    alle = K.lauf(v, q, 6, 5, 100, seed=4)
    teil = K.lauf(v, q, 3, 5, 100, seed=4, wdh0=3)
    assert np.array_equal(alle.n[3:], teil.n) and np.array_equal(alle.wahl[3:], teil.wahl)


def test_form_normal_ist_die_normalquelle_des_kerns():
    mu = np.array([[0.5, 0.0, -1.0]])
    a = A.FormQuelle(mu, np.array([[1.0, 2.0, 0.5]]), 9)
    b = Q.NormalQuelle(mu[0], np.array([1.0, 2.0, 0.5]), 9)
    j = np.arange(20)
    for i in range(3):
        assert np.array_equal(Q.werte(a, 0, i, j), Q.werte(b, 0, i, j))


@pytest.mark.parametrize("form,schiefe", [("normal", 0.0), ("exp+", 2.0), ("exp-", -2.0), ("logn+", 6.18)])
def test_rauschformen_haben_mittel_null_streuung_eins_und_die_schiefe(form, schiefe):
    x = A.form_werte(R.strom_start(5, 1, np.arange(1000))[:, None], np.arange(1000)[None, :], form).ravel()
    assert x.mean() == pytest.approx(0.0, abs=0.01)
    assert x.std() == pytest.approx(1.0, abs=0.03)
    s = np.mean(((x - x.mean()) / x.std()) ** 3)
    assert s == pytest.approx(schiefe, abs=1.2 if form == "logn+" else 0.1)


def test_lagen():
    mu, sigma = A.aufgabe("treppe", 4, 1, 0)
    assert np.allclose(mu, [[0, -0.2, -0.4, -0.6]]) and np.allclose(sigma, 1)
    mu, sigma = A.aufgabe("laut", 3, 1, 0)
    assert mu.tolist() == [[0.5, 0, 0]] and sigma.tolist() == [[2.0, 0.5, 0.5]]
    mu, sigma = A.aufgabe("leise", 3, 1, 0)
    assert sigma.tolist() == [[0.5, 2.0, 2.0]]
    mu, sigma = A.aufgabe("ungleich", 5, 4000, 1)
    assert mu.shape == (4000, 5) and sigma.min() >= 0.5 and sigma.max() <= 2.0
    assert mu.std() == pytest.approx(0.5, abs=0.02)
    assert np.mean(np.log(sigma)) == pytest.approx(0.0, abs=0.02)


# --- Varianzen, OCBA ------------------------------------------------------------------------------------------------------------------------

def test_varianz_eigen_und_gepoolt_von_hand():
    daten = [[1.0, 3.0], [0.0, 4.0, 2.0]]
    m2 = [sum((x - sum(d) / len(d)) ** 2 for x in d) for d in daten]
    n = [len(d) for d in daten]
    assert O.varianz_eigen(m2, n).tolist() == [2.0, 4.0]
    assert O.varianz_gepoolt(m2, n)[0].tolist() == [10 / 3, 10 / 3]
    assert O.varianz_eigen([0.0, 0.0], [3, 3]).tolist() == [O.VAR_BODEN, O.VAR_BODEN]


def test_momente_zusammenlegen_von_hand():
    n, m, q = O.momente_zusammen(np.array([2]), np.array([2.0]), np.array([2.0]), np.array([3]), np.array([2.0]), np.array([8.0]))
    assert (n[0], m[0], q[0]) == (5, 2.0, 10.0)


def test_ocba_anteile_und_naechster_lauf_von_hand():
    a = O.ocba_anteile(np.array([[0.0, -1.0, -2.0]]), np.ones((1, 3)), np.array([0]))[0]
    soll = np.array([math.sqrt(17), 4.0, 1.0]) / (math.sqrt(17) + 5)
    assert np.allclose(a, soll)
    assert a[1] / a[2] == pytest.approx(4.0)                     # doppelter Abstand, ein Viertel der Läufe
    assert np.allclose(a, [0.452, 0.439, 0.110], atol=6e-4)
    fehl = 16 * a - 5
    assert np.allclose(fehl, [2.23, 2.02, -3.25], atol=6e-3)
    los = L.starts(0, L.ZWECK_GLEICHSTAND, np.arange(1))
    assert O.ocba_zuteilen(a[None], np.array([[5, 5, 5]]), 1, los, 0)[0].tolist() == [1, 0, 0]


def test_ocba_laute_zweite_bekommt_den_lauf():
    a = O.ocba_anteile(np.array([[0.0, -1.0, -2.0]]), np.array([[1.0, 4.0, 1.0]]), np.array([0]))[0]
    assert np.allclose(a * 16 / a[1], [math.sqrt(65), 16, 1])
    los = L.starts(0, L.ZWECK_GLEICHSTAND, np.arange(1))
    assert O.ocba_zuteilen(a[None], np.array([[5, 5, 5]]), 1, los, 0)[0].tolist() == [0, 1, 0]


def test_ocba_zwei_varianten_verhaeltnis_der_streuungen():
    a = O.ocba_anteile(np.array([[1.0, 0.0]]), np.array([[9.0, 1.0]]), np.array([0]))[0]
    assert a[0] / a[1] == pytest.approx(3.0)


def test_ocba_zuteilen_von_hand_mit_rest():
    # Anteile 0,5 / 0,3 / 0,2, Ist 2/2/2, Δ = 5: Soll 5,5 / 3,3 / 2,2; Fehlmengen 3,5 / 1,3 / 0,2 (Summe 5) -> 3 / 1 / 0 und ein Rest an den größten Bruchteil (0,5)
    los = L.starts(0, L.ZWECK_GLEICHSTAND, np.arange(1))
    zu = O.ocba_zuteilen(np.array([[0.5, 0.3, 0.2]]), np.array([[2, 2, 2]]), 5, los, 0)[0]
    assert zu.tolist() == [4, 1, 0]


def test_fehlmenge_ohne_ueberschuss_wird_null():
    f = O.ocba_fehlmengen(np.array([[0.9, 0.05, 0.05]]), np.array([[2, 10, 10]]), 1)[0]
    assert f.tolist() == pytest.approx([0.9 * 23 - 2, 0.0, 0.0])


def test_ocba_lehnt_unsinn_ab():
    q = FeldQuelle(np.zeros((1, 3, 30)))
    for kw in ({"n0": 1}, {"n0": 11}, {"delta": 0}, {"var": "x"}):
        with pytest.raises(ValueError):
            O.ocba_lauf(q, 1, 3, 30, **{"n0": 5, **kw})


# --- Gleich verteilt, Los ------------------------------------------------------------------------------------------------------------------------

def test_gleich_zuteilen_rest_per_los_und_ohne_bevorzugung():
    n = G.gleich_zuteilen(4, 14, L.starts(1, L.ZWECK_REST, np.arange(20000)))
    assert (n.sum(axis=1) == 14).all() and set(np.unique(n)) == {3, 4}
    assert np.allclose((n == 4).mean(axis=0), 0.5, atol=0.015)


def test_argmax_los_bricht_gleichstaende_gleichmaessig():
    werte = np.tile([1.0, 2.0, 2.0, 2.0], (30000, 1))
    wahl = L.argmax_los(werte, L.starts(2, L.ZWECK_GLEICHSTAND, np.arange(30000)), 0)
    anteil = np.bincount(wahl, minlength=4) / 30000
    assert anteil[0] == 0 and np.allclose(anteil[1:], 1 / 3, atol=0.012)


# --- Kennzahlen ------------------------------------------------------------------------------------------------------------------------------

def test_gute_wahl_heisst_weniger_als_delta():
    mu = np.array([1.0, 0.5, 0.75, 0.2])
    assert K.gute_menge(mu, 0.5).tolist() == [True, False, True, False]          # genau δ zurück zählt nicht
    richtig, gut, verlust = K.kennzahlen(mu, np.array([0, 1, 2, 3]), 0.5)
    assert richtig.tolist() == [True, False, False, False]
    assert gut.tolist() == [True, False, True, False]
    assert np.allclose(verlust, [0.0, 0.5, 0.25, 0.8])


def test_kennzahlen_mit_mitteln_je_wiederholung_und_versatz():
    mu = np.array([[9.0, 0.0], [0.0, 9.0], [5.0, 4.0]])
    richtig, _, verlust = K.kennzahlen(mu, np.array([1, 0]), wdh0=1)
    assert richtig.tolist() == [True, True] and verlust.tolist() == [0.0, 0.0]


def test_pcs_gleich_exakt_zwei_varianten_geschlossen():
    from scipy.stats import norm

    for n in (1, 7, 30):
        assert K.pcs_gleich_exakt([0.5, 0.0], 1.0, n) == pytest.approx(norm.cdf(0.5 * math.sqrt(n / 2)), abs=1e-9)
    with pytest.raises(ValueError):
        K.pcs_gleich_exakt([1.0, 1.0, 0.0], 1.0, 5)


# --- Knowledge Gradient ------------------------------------------------------------------------------------------------------------------------

def test_kg_von_hand_bekannte_varianz():
    mittel = np.array([[0.0, -0.2, -0.6]])
    n = np.array([[8, 4, 4]])
    sigma = np.sqrt(1.0 / (n * (n + 1)))[0]
    assert np.allclose(sigma, [0.1179, 0.2236, 0.2236], atol=5e-5)
    zeta = np.abs(mittel - G.kg_andere_maxima(mittel))[0] / sigma
    assert np.allclose(zeta, [1.697, 0.894, 2.683], atol=6e-4)
    werte = np.exp(G.kg_logwerte(mittel, np.ones((1, 3)), n, False))[0]
    assert np.allclose(werte, [0.0022, 0.0227, 0.0003], atol=5e-5)
    assert int(np.argmax(werte)) == 1                              # gemessen wird die zweite, nicht die beste


def test_andere_maxima_von_hand():
    assert G.kg_andere_maxima(np.array([[3.0, 1.0, 2.0]])).tolist() == [[2.0, 3.0, 3.0]]
    assert G.kg_andere_maxima(np.array([[3.0, 3.0]])).tolist() == [[3.0, 3.0]]


def test_psi_normaler_grenzfall_und_schwere_tails():
    from scipy.stats import norm

    f = norm.pdf(1.0) - norm.sf(1.0)
    assert float(G.psi_student(200000, 1.0)) == pytest.approx(f, abs=1e-4)
    assert float(G.psi_student(3, 1.0)) > f


def test_kg_student_ab_drei_laeufen():
    q = FeldQuelle(np.random.default_rng(1).normal(size=(1, 3, 20)))
    with pytest.raises(ValueError):
        G.sequentiell_lauf(q, 1, 3, 12, "kg", "student", 2)
    with pytest.raises(ValueError):
        G.kg_logwerte(np.zeros((1, 3)), np.ones((1, 3)), np.array([[2, 3, 3]]), True)
    G.sequentiell_lauf(q, 1, 3, 12, "kg", "student", 3)
    assert not K.zulaessig(K.Verfahren("kg", "student", 2), 3, 12)
    assert K.zulaessig(K.Verfahren("kg", "eingesetzt", 2), 3, 12)


# --- Sequential Halving -------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("k,T,plan,verbraucht", [
    (10, 300, [(10, 7), (5, 15), (3, 25), (2, 40)], 300),
    (15, 450, [(15, 7), (8, 14), (4, 28), (2, 60)], 449),
    (20, 600, [(20, 6), (10, 12), (5, 24), (3, 40), (2, 60)], 600)])
def test_halbierungsplan_von_hand(k, T, plan, verbraucht):
    assert H.halbierungsplan(k, T) == (plan, verbraucht)


def test_halbierungsplan_haelt_jedes_budget_ein():
    for k in range(2, 41):
        for tk in (10, 30, 100):
            plan, benutzt = H.halbierungsplan(k, k * tk)
            assert benutzt <= k * tk and k * tk - benutzt < plan[-1][0] and min(t for _, t in plan) >= 1


def test_je_runde_und_alle_laeufe_entscheiden_aus_verschieden_vielen_laeufen():
    plan, _ = H.halbierungsplan(10, 300)
    assert plan[-1][1] == 40 and sum(t for _, t in plan) == 87


def test_halbierung_von_hand_je_runde_gegen_alle():
    # k = 3, T = 12: Runde 1 je 2 Läufe, Runde 2 mit 2 Varianten je 3 Läufe. Variante 0 ist in Runde 1 weit vorn und in Runde 2 knapp hinten.
    x = np.zeros((1, 3, 12))
    x[0, 0] = [10, 10, 1, 1, 1] + [0] * 7
    x[0, 1] = [2, 2, 2, 2, 2] + [0] * 7
    x[0, 2] = [0, 0, 0, 0, 0] + [0] * 7
    q = FeldQuelle(x)
    plan, _ = H.halbierungsplan(3, 12)
    assert plan == [(3, 2), (2, 3)]
    je_runde = H.halving_lauf(q, 1, 3, 12, spur=True)
    assert je_runde.spur[0]["bleibt"].tolist() == [0, 1]
    assert int(je_runde.wahl[0]) == 1                         # Runde 2: 1,0 gegen 2,0
    alle = H.halving_lauf(q, 1, 3, 12, alle=True)
    assert int(alle.wahl[0]) == 0                             # alle Läufe: 23/5 gegen 2


def test_halving_vorlauf_nur_mit_allen_laeufen_und_budget():
    q = FeldQuelle(np.random.default_rng(0).normal(size=(1, 5, 50)))
    with pytest.raises(ValueError):
        H.halving_lauf(q, 1, 5, 100, alle=False, n0=3)
    erg = H.halving_lauf(q, 1, 5, 100, alle=True, n0=3)
    assert erg.n.sum() <= 100 and erg.n.min() >= 3
    with pytest.raises(ValueError):
        H.halbierungsplan(10, 15)


def test_behalte_beste_gleichstaende_zufaellig():
    punkte = np.zeros((30000, 4))
    bleibt = H.behalte_beste(punkte, 2, L.starts(3, L.ZWECK_HALBIEREN, np.arange(30000)), 0)
    assert np.allclose(np.bincount(bleibt.ravel(), minlength=4) / 30000, 0.5, atol=0.012)


# --- Top-Two -------------------------------------------------------------------------------------------------------------------------------

def test_toptwo_ohne_streuung_waehlt_die_beste_oder_nach_der_naeherung():
    mittel = np.array([[5.0, 0.0, -1.0]])
    var = np.full((1, 3), 1e-12)
    n = np.full((1, 3), 5)
    for schritt in range(20):
        wahl, info = G.toptwo_wahl(mittel, var, n, "normal", L.starts(1, L.ZWECK_TOPTWO, np.arange(1)), schritt)
        assert info["erste"][0] == 0
        if info["zweiter_gesucht"][0]:
            assert info["rueckfall"] == 1 and wahl[0] == 1       # kein Neuzug schlägt die Beste; die Näherung nimmt die Zweite
        else:
            assert wahl[0] == 0


# --- Verfahrensschlüssel ---------------------------------------------------------------------------------------------------------------------

def test_schluessel_namen_und_zulaessigkeit():
    v = K.Verfahren.aus("kg/student/5")
    assert v.schluessel == "kg/student/5"
    assert P.name("kg/student/5") == "Knowledge Gradient (Student, n0 = 5)"
    assert P.name("halving/alle/3", kurz=True) == "Sequential Halving (alle Läufe, Vorlauf 3)"
    assert P.name("gleich/-/0") == "gleich verteilt"
    with pytest.raises(ValueError):
        K.Verfahren("ocba", "student", 5)
    assert not K.zulaessig(K.Verfahren("ocba", "eigen", 20), 5, 50)
    with pytest.raises(ValueError):
        K.lauf(K.Verfahren("ocba", "eigen", 20), None, 1, 5, 50)


def test_gepoolte_annahme_nur_bei_gleichen_streuungen_richtig():
    assert P.annahme_gleiche_streuung_gilt("syn_k20_tk30_unguenstig_normal")
    assert not P.annahme_gleiche_streuung_gilt("syn_k20_tk30_laut_normal")
    assert not P.annahme_gleiche_streuung_gilt("syn_k5_tk30_ungleich_normal")
    assert not P.annahme_gleiche_streuung_gilt("veh_tk30_unabhaengig")


def test_45_verschiedene_aufgaben():
    assert len(P.AUFGABEN) == len(set(P.AUFGABEN)) == 45
    assert sum(1 for z in P.AUFGABEN if z.startswith("syn")) == 42 and len(P.FEST32) == 32
    for z in P.AUFGABEN:
        P.zerlege(z)


@pytest.mark.parametrize("verfahren", ["gleich/-/0", "ocba/eigen/5", "ocba/gepoolt/5", "kg/student/5", "kg/gepoolt/5", "toptwo/t/5", "toptwo/normal/5",
                                       "halving/runde/0", "halving/alle/0", "halving/alle/5"])
def test_budget_und_wahl_bei_jedem_verfahren(verfahren):
    mu, sigma = A.aufgabe("unguenstig", 6, 20, 8)
    q = A.FormQuelle(mu, sigma, 8)
    v = K.Verfahren.aus(verfahren)
    erg = K.lauf(v, q, 20, 6, 120, seed=8)
    gesamt = erg.n.sum(axis=1)
    if v.regel == "halving":
        assert (gesamt <= 120).all() and (gesamt > 114).all()
    else:
        assert (gesamt == 120).all()
        assert (erg.mittel[np.arange(20), erg.wahl] >= erg.mittel.max(axis=1) - 1e-12).all()


def test_spur_der_gleichverteilung_reihum_und_vollstaendig():
    mu, sigma = A.aufgabe("unguenstig", 4, 1, 2)
    erg = K.lauf(K.Verfahren("gleich", "-", 0), A.FormQuelle(mu, sigma, 2), 1, 4, 42, seed=2, spur=True)
    assert [int(np.argmax(s["zu"])) for s in erg.spur[:8]] == [0, 1, 2, 3, 0, 1, 2, 3]
    assert len(erg.spur) == 42 and sum(s["zu"] for s in erg.spur).tolist() == erg.n[0].tolist()
