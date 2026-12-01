"""Verdikte als reine Funktionen: jeder Zweig, die Schwellen und die Zahlen im Satz."""

import pytest

import lfv_evaluation as ev
import lfv_zellen as P


def eintrag(pcs, d, se, eoc=0.1, d_eoc=0.0, se_eoc=0.01):
    return {"pcs": pcs, "d_pcs": d, "se_d_pcs": se, "eoc": eoc, "d_eoc": d_eoc, "se_d_eoc": se_eoc}


# --- Schwellen -----------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("d,se,schwelle,soll", [
    (0.011, 0.005, 0.005, "vorn"), (0.0101, 0.005, 0.005, "vorn"), (0.010, 0.005, 0.005, "offen"),   # genau 2 SE zählt nicht
    (0.004, 0.001, 0.005, "offen"), (0.005, 0.001, 0.005, "vorn"), (-0.005, 0.001, 0.005, "hinten"), (-0.0049, 0.001, 0.005, "offen"),
    (-0.011, 0.005, 0.0, "hinten"), (0.0, 0.0, 0.0, "offen")])
def test_kategorie(d, se, schwelle, soll):
    assert ev.kategorie(d, se, schwelle) == soll


def test_zellen_kategorie_lkw_nach_opportunitaetskosten_und_ohne_pcs_schwelle():
    e = eintrag(0.5, -0.2, 0.001, d_eoc=-0.003, se_eoc=0.001)
    assert ev.zellen_kategorie("veh_tk30_unabhaengig", e) == "vorn"             # kleinere EOC ist besser, PCS zählt nicht
    assert ev.zellen_kategorie("syn_k5_tk10_unguenstig_normal", e) == "hinten"
    assert ev.zellen_kategorie("veh_tk30_unabhaengig", eintrag(0.5, 0.2, 0.001, d_eoc=0.003, se_eoc=0.001)) == "hinten"


def test_zaehle_mit_fehlenden_zellen():
    tab = {"zellen": {"a": {"methoden": {"m": eintrag(0.5, 0.2, 0.01)}}, "b": {"methoden": {}}}}
    tab["zellen"]["syn_k5_tk10_unguenstig_normal"] = tab["zellen"].pop("a")
    tab["zellen"]["syn_k5_tk30_unguenstig_normal"] = tab["zellen"].pop("b")
    z = ev.zaehle(tab, "m", ("syn_k5_tk10_unguenstig_normal", "syn_k5_tk30_unguenstig_normal"))
    assert (len(z["vorn"]), len(z["fehlt"])) == (1, 1)


# --- Lauf und Kernfrage -------------------------------------------------------------------------------------------------------------------

def test_verdikt_lauf_beide_zweige():
    art, text = ev.verdict_lauf("V1", True, 0.0, False, "V1")
    assert art == "success" and "wirklich beste Variante" in text
    art, text = ev.verdict_lauf("V3", False, 0.5, False, "V1")
    assert art == "info" and "**0,50**" in text and "V1" in text
    assert "Kosteneinheiten je Schicht" in ev.verdict_lauf("(2,2,6)", False, 3.2, True, "(3,3,4)")[1]


@pytest.mark.parametrize("v,h,o,art", [(40, 0, 5, "success"), (30, 8, 7, "info"), (5, 30, 10, "warning"), (0, 0, 45, "info")])
def test_verdikt_kern_arten_und_zahlen(v, h, o, art):
    z = {"vorn": [0] * v, "hinten": [0] * h, "offen": [0] * o, "fehlt": [], "gleich": [0] * (o - o // 2), "knapp_vorn": [0] * (o // 2), "knapp_hinten": []}
    a, text = ev.verdict_kern("X", z)
    assert a == art and f"{v} von {v + h + o}" in text and f"in {h} dahinter" in text and "keine Zusage" in text
    assert f"offen: {o}. Davon höchstens 2 Standardfehler Unterschied: {o - o // 2}" in text and f"weniger als 0,005: {o // 2} davor, 0 dahinter" in text


def test_verdikt_kern_ohne_offene_und_ohne_vorsprung():
    z = {"vorn": [0] * 45, "hinten": [], "offen": [], "fehlt": [], "gleich": [], "knapp_vorn": [], "knapp_hinten": []}
    a, text = ev.verdict_kern("X", z)
    assert a == "success" and "offen" not in text


def test_verdikt_kern_gleich_und_nicht_gemessen():
    assert "Vergleichsgröße" in ev.verdict_kern("gleich", {"vorn": [], "hinten": [], "offen": [], "fehlt": []}, True)[1]
    assert "nicht in der Übersicht" in ev.verdict_kern("X", {"vorn": [], "hinten": [], "offen": [], "fehlt": [1]})[1]


# --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------

def test_e1_kein_unterschied_genau_an_der_marke():
    art, text = ev.verdict_e1("X", 200, 0.90, 0.86, 0.04, 0.02)
    assert art == "info" and "kein Unterschied zu sehen" in text and "90,0 %" in text and "+4,0 ± 2,0 Punkte" in text
    text = ev.verdict_e1("X", 200, 0.91, 0.86, 0.05, 0.02)[1]
    assert "kein Unterschied zu sehen" not in text and "kein Rangurteil" not in text and "Rangurteil" in text


@pytest.mark.parametrize("d,art,wort", [(0.05, "success", "über gleich verteilt"), (-0.05, "warning", "unter gleich verteilt"),
                                        (0.001, "info", "nicht von gleich verteilt zu unterscheiden (höchstens 2 Standardfehler)")])
def test_e1_mit_vorgerechneter_zelle(d, art, wort):
    gef = {"M": 10000, "x": eintrag(0.9, d, 0.003), "g": {"pcs": 0.85}}
    a, text = ev.verdict_e1("X", 200, 0.9, 0.86, 0.0, 0.02, gefroren=gef)
    assert a == art and wort in text and "10 000" in text and "0,900 gegen 0,850." in text


def test_e1_ohne_verteilen_und_gleich():
    assert "Vergleichsgröße" in ev.verdict_e1("gleich verteilt", 200, 0.8, 0.8, 0.0, 0.0, ist_gleich=True)[1]
    a, text = ev.verdict_e1("X", 200, 0.8, 0.8, 0.0, 0.0, ohne_verteilen=True)
    assert a == "info" and "nichts nach Zwischenstand" in text


# --- Experiment 2 ----------------------------------------------------------------------------------------------------------------------------

def test_e2_alle_zweige():
    g = {"pcs": 0.859}
    a, t = ev.verdict_e2("OCBA", 2, eintrag(0.768, -0.09, 0.004), g)
    assert a == "warning" and "schlechter als gleich verteilt: 0,768 gegen 0,859" in t
    a, t = ev.verdict_e2("OCBA", 20, eintrag(0.949, 0.09, 0.003), g, (0.768, 0.949))
    assert a == "success" and "über gleich verteilt: 0,949 gegen 0,859" in t and "zwischen 0,768 und 0,949" in t
    a, t = ev.verdict_e2("OCBA", 3, eintrag(0.861, 0.002, 0.003), g)
    assert a == "info" and "kein Unterschied zu sehen (höchstens 2 Standardfehler; 0,861 gegen 0,859)" in t
    a, t = ev.verdict_e2("KG (Student)", 2, None, g)
    assert a == "info" and "nicht definiert" in t


def test_e2_uebersicht_zahl_der_rueckstaende():
    a, t = ev.verdict_e2_uebersicht("X", 3, 0, 32)
    assert a == "info" and "keiner der 32 Aufgaben" in t
    assert "in 1 von 32 Aufgabe " in ev.verdict_e2_uebersicht("X", 5, 1, 32)[1]
    a, t = ev.verdict_e2_uebersicht("X", 2, 10, 32)
    assert a == "warning" and "10 von 32 Aufgaben" in t


def test_e2_schluessel_student_ab_drei():
    assert ev.e2_schluessel("kg/student", 2) is None
    assert ev.e2_schluessel("kg/student", 3) == "kg/student/3"
    assert ev.e2_schluessel("toptwo/t", 2) == "toptwo/t/2"


# --- Experiment 3 ------------------------------------------------------------------------------------------------------------------------------

def zeilen(diffs):
    return [(tk, eintrag(0.5 + d, d, 0.003), {"pcs": 0.5}) for tk, d in zip(P.BUDGET_RASTER, diffs)]


def test_e3_ueber_dann_unter():
    a, t = ev.verdict_e3("OCBA", 5, "unguenstig", zeilen([0.1, 0.1, 0.05, -0.03, -0.05]))
    assert a == "warning" and "bei 10, 20 und 30 Läufen je Variante über gleich verteilt; bei 50 und 100 Läufen je Variante unter gleich verteilt" in t
    assert ". Bei 100 je Variante: 0,450 gegen 0,500." in t


def test_e3_alle_ueber_alle_offen_und_gemischt():
    a, t = ev.verdict_e3("OCBA", 5, "gestreut", zeilen([0.1] * 5))
    assert a == "success" and "auf allen 5 Budgets über gleich verteilt" in t
    a, t = ev.verdict_e3("OCBA", 2, "gestreut", zeilen([0.0] * 5))
    assert a == "info" and "auf allen 5 Budgets nicht von gleich verteilt zu unterscheiden" in t
    a, t = ev.verdict_e3("OCBA", 2, "gestreut", zeilen([0.05, 0.03, 0.01, 0.0, -0.002]))
    assert a == "info" and "bei 50 und 100 Läufen je Variante nicht von gleich verteilt zu unterscheiden" in t


def test_e3_mit_abgestimmtem_n0_nennt_die_werte_je_zweig():
    rand = [(5, 70, eintrag(0.99, -0.001, 0.001), {"pcs": 0.991}), (20, 50, eintrag(0.97, -0.02, 0.002), {"pcs": 0.99})]
    t = ev.verdict_e3("OCBA", 5, "unguenstig", zeilen([0.1] * 5), rand)[1]
    assert "k = 5 mit n0 = 70: 0,990 gegen 0,991, nicht von gleich verteilt zu unterscheiden (höchstens 2 Standardfehler)" in t
    assert "k = 20 mit n0 = 50: 0,970 gegen 0,990, unter gleich verteilt" in t and "nicht gemessen" in t


# --- Experimente 4 und 5 ---------------------------------------------------------------------------------------------------------------------

def test_e4_fuehrt_oder_gleichauf_und_standard_darunter():
    a, t = ev.verdict_e4(["OCBA (gepoolte Varianz, n0 = 5) [Annahme gleicher Streuungen, hier falsch]"], [])
    assert a == "info" and "führt hier **OCBA" in t and "Annahme gleicher Streuungen, hier falsch" in t and "Keine Standardfassung" in t
    a, t = ev.verdict_e4(["A", "B", "C"], ["Y"])
    assert a == "warning" and "A, B und C gleichauf" in t and "Mit der Standardfassung liegt Y unter gleich verteilt." in t
    assert "liegen Y und Z unter" in ev.verdict_e4(["A"], ["Y", "Z"])[1]


def test_e5_zweige():
    a, t = ev.verdict_e5(30, "standard", ["KG"], [], [])
    assert a == "info" and "**KG** hat die kleinsten Opportunitätskosten" in t
    assert "Schlechter als gleich verteilt: keines; nicht unterschieden (höchstens 2 Standardfehler): keines." in t
    a, t = ev.verdict_e5(10, "abgestimmt", ["A", "B"], ["C"], ["D", "E"])
    assert a == "warning" and "A und B liegen gleichauf" in t
    assert "Schlechter als gleich verteilt: C; nicht unterschieden (höchstens 2 Standardfehler): D und E." in t
    assert t.startswith("Einstellung abgestimmt, 10 Läufe je Verteilung: ")


def tab_paar():
    meth = {"g": {"eoc": 0.30, "pcs": 0.5}, "a": {"eoc": 0.10, "pcs": 0.9}, "b": {"eoc": 0.11, "pcs": 0.89}, "c": {"eoc": 0.20, "pcs": 0.7}}
    paare = {"a|b": {"d_pcs": 0.01, "se_d_pcs": 0.01, "d_eoc": -0.01, "se_d_eoc": 0.001},
             "a|c": {"d_pcs": 0.2, "se_d_pcs": 0.01, "d_eoc": -0.1, "se_d_eoc": 0.01},
             "a|g": {"d_pcs": 0.4, "se_d_pcs": 0.01, "d_eoc": -0.2, "se_d_eoc": 0.01}}
    return {"zellen": {"z": {"methoden": meth}}, "paare": {"z": paare}}


def test_paar_vorzeichen_in_beiden_richtungen():
    tab = tab_paar()
    assert ev.paar(tab, "z", "a", "b") == (0.01, 0.01)
    assert ev.paar(tab, "z", "b", "a") == (-0.01, 0.01)
    assert ev.paar(tab, "z", "a", "a") == (0.0, 0.0)


def test_spitze_fuehrt_oder_gleichauf_je_nach_mass():
    tab = tab_paar()
    reihe, oben = ev.spitze(tab, "z", ["g", "b", "c", "a"], "eoc", False)
    assert reihe == ["a", "b", "c", "g"] and oben == ["a"]               # 10 SE vor der Zweiten: führt
    _, oben = ev.spitze(tab, "z", ["g", "b", "c", "a"], "pcs", True)
    assert oben == ["a", "b"]                                              # nur 1 SE: gleichauf


def test_anzeige_name_markiert_falsche_annahme():
    assert "hier falsch" in ev.anzeige_name("ocba/gepoolt/5", "syn_k20_tk30_laut_normal")
    assert "hier falsch" not in ev.anzeige_name("ocba/gepoolt/5", "syn_k20_tk30_unguenstig_normal")
    assert "hier falsch" not in ev.anzeige_name("ocba/eigen/5", "veh_tk30_gemeinsam")


# --- effektive Einstellungen ------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("verfahren,n0,je,soll,hinweise", [
    ("gleich", 5, 30, "gleich/-/0", 0), ("halving/alle", 5, 30, "halving/alle/0", 0), ("ocba/eigen", 5, 30, "ocba/eigen/5", 0),
    ("kg/student", 2, 30, "kg/student/3", 1), ("ocba/eigen", 20, 10, "ocba/eigen/10", 2), ("toptwo/t", 10, 10, "toptwo/t/10", 1),
    ("kg/eingesetzt", 2, 30, "kg/eingesetzt/2", 0)])
def test_effektives_verfahren_und_hinweise(verfahren, n0, je, soll, hinweise):
    v, h = ev.effektives_verfahren(verfahren, n0, je)
    assert v.schluessel == soll and len(h) == hinweise
