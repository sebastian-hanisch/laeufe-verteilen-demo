"""Jedes Verdikt-Wort über den Vergleich mit der Gleichverteilung folgt aus der gepaarten Differenz und ihrem Standardfehler.

Fünf Ausgänge: vorn, knapp vorn (mehr als 2 Standardfehler, aber weniger als die Schwelle), nicht zu unterscheiden (höchstens 2 Standardfehler), knapp hinten,
hinten. „Nicht zu unterscheiden“ darf ein Satz nur sagen, wenn der Unterschied höchstens 2 Standardfehler beträgt. Geprüft an gebauten Fällen und an allen
Zellen der eingefrorenen Tabellen, die ein Verdikt liest."""

import re

import pytest

import lfv_constants as C
import lfv_evaluation as ev
import lfv_zellen as P

TAB = ev.tabellen()
UNUNTERSCHEIDBAR = re.compile(r"nicht (?:von gleich verteilt )?(?:zu )?unterscheid|nicht unterschieden|kein Unterschied")


def eintrag(d, se, pcs=0.9):
    return {"pcs": pcs, "d_pcs": d, "se_d_pcs": se, "eoc": 0.1, "d_eoc": -d, "se_d_eoc": se}


@pytest.mark.parametrize("d,se,soll", [
    (0.02, 0.003, "vorn"), (0.005, 0.001, "vorn"), (0.0049, 0.001, "knapp_vorn"), (0.0008, 0.0003, "knapp_vorn"), (0.0020001, 0.001, "knapp_vorn"),
    (0.002, 0.001, "gleich"), (0.012, 0.0061, "gleich"), (0.0, 0.0, "gleich"), (-0.002, 0.001, "gleich"), (-0.003, 0.001, "knapp_hinten"),
    (-0.005, 0.001, "hinten"), (-0.2, 0.01, "hinten")])
def test_lage_gegen_gleich_an_den_grenzen(d, se, soll):
    assert ev.lage_gegen_gleich(d, se, 0.005) == soll
    assert ev.kategorie(d, se, 0.005) == {"vorn": "vorn", "hinten": "hinten"}.get(soll, "offen")


def test_ohne_schwelle_gibt_es_kein_knapp():
    for d in (-0.2, -0.003, -0.002, 0.0, 0.002, 0.003, 0.2):
        assert ev.lage_gegen_gleich(d, 0.001, 0.0) in ("vorn", "hinten", "gleich")


@pytest.mark.parametrize("d,se", [(0.0008, 0.000316), (0.00375, 0.001029), (-0.0033, 0.00072)])
def test_messbarer_aber_kleiner_unterschied_heisst_nicht_ununterscheidbar(d, se):
    """Die Fälle aus den Tabellen (2,5, 3,6 und 4,6 Standardfehler, jeweils unter 0,005): kein Verdikt darf „nicht zu unterscheiden“ sagen."""
    x = eintrag(d, se)
    g = {"pcs": 0.89}
    saetze = [ev.verdict_e1("X", 200, 0.9, 0.86, 0.0, 0.02, gefroren={"M": 10000, "x": x, "g": g})[1].split("Vorgerechnet")[1],
              ev.verdict_e2("X", 5, x, g)[1], ev.verdict_e3("OCBA", 5, "unguenstig", [(10, x, g)] * 5)[1],
              ev.verdict_e3("OCBA", 5, "unguenstig", [(10, eintrag(0.1, 0.003), g)] * 5, [(5, 50, x, g)])[1].split("Mit abgestimmtem n0")[1]]
    for satz in saetze:
        assert not UNUNTERSCHEIDBAR.search(satz), satz
        assert "mehr als 2 Standardfehler, aber weniger als 0,005" in satz and ("knapp über" if d > 0 else "knapp unter") in satz, satz


def test_ununterscheidbar_nur_bei_hoechstens_zwei_standardfehlern():
    x, g = eintrag(0.0018, 0.001), {"pcs": 0.89}
    for satz in (ev.verdict_e2("X", 5, x, g)[1], ev.verdict_e3("OCBA", 5, "gestreut", [(10, x, g)] * 5)[1],
                 ev.verdict_e1("X", 200, 0.9, 0.86, 0.0, 0.02, gefroren={"M": 10000, "x": x, "g": g})[1]):
        assert UNUNTERSCHEIDBAR.search(satz) and "höchstens 2 Standardfehler" in satz, satz


def test_zaehlung_trennt_die_offenen_nach_dem_standardfehler():
    for s in P.STANDARD8[1:]:
        z = ev.zaehle(TAB, s)
        assert sorted(z["offen"]) == sorted(z["gleich"] + z["knapp_vorn"] + z["knapp_hinten"])
        for zelle in z["offen"]:
            e = TAB["zellen"][zelle]["methoden"][s]
            d, se = (-e["d_eoc"], e["se_d_eoc"]) if zelle.startswith("veh") else (e["d_pcs"], e["se_d_pcs"])
            assert (abs(d) <= 2 * se) == (zelle in z["gleich"])
        satz = ev.verdict_kern(P.name(s), z)[1]
        assert "gar nicht unterscheidbar" not in satz
        if z["offen"]:
            assert (f"offen: {len(z['offen'])}. Davon höchstens 2 Standardfehler Unterschied: {len(z['gleich'])}; mehr als 2 Standardfehler, aber weniger als "
                    f"0,005: {len(z['knapp_vorn'])} davor, {len(z['knapp_hinten'])} dahinter.") in satz, satz


def test_knowledge_gradient_student_hat_zwei_knappe_vorspruenge():
    z = ev.zaehle(TAB, "kg/student/5")
    assert (len(z["vorn"]), len(z["hinten"]), len(z["gleich"]), len(z["knapp_vorn"]), len(z["knapp_hinten"])) == (43, 0, 0, 2, 0)


def test_budget_rand_verdikt_nennt_knappen_vorsprung():
    satz = ev.verdict_e3("OCBA", 5, "unguenstig", ev.e3_zeilen(TAB, "unguenstig", "ocba/eigen/5"), ev.e3_rand(TAB))[1]
    rand = satz.split("Mit abgestimmtem n0")[1]
    assert rand.count("knapp über gleich verteilt") == 2 and not UNUNTERSCHEIDBAR.search(rand)


def test_spitze_fuehrt_nur_wenn_keine_andere_innerhalb_zweier_standardfehler_liegt():
    """Die Zweite liegt mehr als 2 gepaarte Standardfehler zurück, die Dritte (größerer Standardfehler) nicht: Dann führt die Erste nicht allein."""
    tab = {"zellen": {"z": {"methoden": {"a": {"pcs": 0.90}, "b": {"pcs": 0.88}, "c": {"pcs": 0.87}}}},
           "paare": {"z": {"a|b": {"d_pcs": 0.02, "se_d_pcs": 0.001}, "a|c": {"d_pcs": 0.03, "se_d_pcs": 0.02}}}}
    reihe, oben = ev.spitze(tab, "z", ["c", "b", "a"], "pcs", True)
    assert reihe == ["a", "b", "c"] and oben == ["a", "c"]


def test_verdikt_e4_nennt_knappe_rueckstaende():
    a, t = ev.verdict_e4(["A"], [], "abgestimmt", ["Y"])
    assert a == "info" and "Knapp unter gleich verteilt (mehr als 2 Standardfehler, aber weniger als 0,005): Y." in t
    assert "Keine Standardfassung liegt hier um mehr als 2 Standardfehler und mindestens 0,005 unter gleich verteilt." in t
    assert "Knapp unter" not in ev.verdict_e4(["A"], ["Z"])[1]
    for zelle in P.STRUKTUR_ZELLEN:
        oben, unter, knapp = ev.e4_auswertung(TAB, zelle, "abgestimmt")
        assert knapp == [] and oben


# --- frisch simulierte Gegenprobe -------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("modus,besser,schlechter", [("unabhaengig", 4, 0), ("gemeinsam", 0, 1)])
def test_frische_rechnung_gegen_gleich_verteilt(modus, besser, schlechter):
    zelle = P.veh(30, modus)
    gruppen = ev.frisch_gegen_gleich(TAB, zelle)
    assert (len(gruppen["besser"]), len(gruppen["schlechter"]), len(gruppen["offen"])) == (besser, schlechter, 4 - besser - schlechter)
    for art, namen in gruppen.items():
        for s in namen:
            e = TAB["frisch"][zelle]["methoden"][s]
            assert {"besser": e["d_eoc"] < -2 * e["se_d_eoc"], "schlechter": e["d_eoc"] > 2 * e["se_d_eoc"], "offen": abs(e["d_eoc"]) <= 2 * e["se_d_eoc"]}[art]


def test_verdikt_frisch_jeder_zweig():
    a, t = ev.verdict_frisch(["A", "B"], [], [])
    assert a == "info" and "besser (mehr als 2 Standardfehler): A und B" in t and "schlechter: keines" in t and "höchstens 2 Standardfehler): keines" in t
    a, t = ev.verdict_frisch([], ["C"], ["A", "B"])
    assert a == "warning" and "schlechter: C" in t and "nicht unterschieden (höchstens 2 Standardfehler): A und B" in t


def test_weitere_fassungen_text_zu_halbieren_mit_vorlauf():
    text = C.WEITERE_TEXT["Sequential Halving mit Vorlauf"]
    assert "Nur in vorgerechneten Tabellen" not in text and "Experiment 2" in text
    assert "halving/alle" in C.E2_FASSUNGEN
