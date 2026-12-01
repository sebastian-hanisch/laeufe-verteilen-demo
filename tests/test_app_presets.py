"""AppTest über alle Presets und die Ränder der Regler: keine Fehler, und die Verdikt-Zeilen passen zu den Zahlen daneben."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import lfv_constants as C
import lfv_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
ARTEN = ("success", "info", "warning", "error")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio")


def _app():
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def meldungen(at):
    return [(art, m.value) for art in ARTEN for m in getattr(at, art)]


def finde(at, teil):
    treffer = [(a, t) for a, t in meldungen(at) if teil in t]
    assert treffer, (teil, meldungen(at))
    return treffer


ERWARTET = {
    "Beste knapp vorn": [
        ("info", "**OCBA (eigene Varianz, n0 = 5)** lag in 40 von 45 gemessenen Aufgaben vor der Gleichverteilung und in 3 dahinter"),
        ("info", "Nach dieser Zählweise offen: 2. Davon höchstens 2 Standardfehler Unterschied: 2;"),
        ("success", "Hier liegt **OCBA, eigene Varianz** mit n0 = 5 über gleich verteilt: 0,893 gegen 0,860"),
        ("warning", "bei 10, 20 und 30 Läufen je Variante über gleich verteilt; bei 50 und 100 Läufen je Variante unter gleich verteilt"),
        ("info", "führt hier **KG (gepoolte Varianz, n0 = 2)**. Keine Standardfassung liegt hier um mehr als 2 Standardfehler und mindestens 0,005 unter"),
        ("info", "**OCBA (eigene Varianz, n0 = 5)** hat die kleinsten Opportunitätskosten. Schlechter als gleich verteilt: keines")],
    "Zu kurzer Anlauf": [
        ("warning", "Hier verteilt **OCBA, eigene Varianz** mit n0 = 2 schlechter als gleich verteilt: 0,767 gegen 0,860"),
        ("warning", "in 12 von 32 Aufgaben"),
        ("warning", "bei 10 Läufen je Variante über gleich verteilt; bei 20, 30, 50 und 100 Läufen je Variante unter gleich verteilt")],
    "Gestreut": [
        ("success", "Hier liegt **OCBA, eigene Varianz** mit n0 = 2 über gleich verteilt: 0,735 gegen 0,723"),
        ("info", "bei 10, 20 und 30 Läufen je Variante über gleich verteilt; bei 50 und 100 Läufen je Variante nicht von gleich verteilt zu unterscheiden")],
    "Beste streut laut (20)": [
        ("info", "**Sequential Halving (je Runde)** lag in 29 von 45"),
        ("warning", "führt hier **Top-Two (t-Posterior, n0 = 5)**. Mit der Standardfassung liegen OCBA (eigene Varianz, n0 = 5) und Sequential Halving (je Runde) unter gleich verteilt")],
    "Beste streut leise (20)": [
        ("info", "führt hier **OCBA (gepoolte Varianz, n0 = 5) [Annahme gleicher Streuungen, hier falsch]**. Keine Standardfassung"),
        ("success", "**Top-Two (t-Posterior, n0 = 5)** lag in 43 von 45")],
    "Lkw-Abfertigung": [
        ("success", "**Knowledge Gradient (Student, n0 = 5)** lag in 43 von 45"),
        ("info", "Einstellung Standard, 30 Läufe je Verteilung: **OCBA (eigene Varianz, n0 = 5)** hat die kleinsten Opportunitätskosten")],
    "Lkw, gemeinsame Zufallszahlen": [
        ("warning", "Einstellung Standard, 30 Läufe je Verteilung: **Sequential Halving (je Runde)** hat die kleinsten Opportunitätskosten. "
                    "Schlechter als gleich verteilt: Top-Two (t-Posterior, n0 = 5); nicht unterschieden (höchstens 2 Standardfehler): keines."),
        ("warning", "Frisch simuliert, gepaart gegen gleich verteilt: besser (mehr als 2 Standardfehler): keines; schlechter: Top-Two (t-Posterior, n0 = 5); "
                    "nicht unterschieden (höchstens 2 Standardfehler): OCBA (eigene Varianz, n0 = 5), KG (Student, n0 = 5) und Sequential Halving (je Runde).")],
}


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_zeigt_die_erwarteten_verdikte(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    for art, teil in ERWARTET[name]:
        assert any(a == art for a, _ in finde(at, teil)), (name, art, teil, meldungen(at))


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(key)


@pytest.mark.parametrize("key", list(P.SETTING_SPECS))
def test_jede_option_und_jeder_rand_eines_reglers(key):
    spec = P.SETTING_SPECS[key]
    at = _app()
    for wert in (spec.options or (spec.lo, spec.hi)):
        _regler(at, key).set_value(wert).run()
        assert not at.exception, (key, wert, [str(e) for e in at.exception])
        assert not at.error, (key, wert, [e.value for e in at.error])


@pytest.mark.parametrize("lage", C.LAGEN)
@pytest.mark.parametrize("verfahren", C.VERFAHREN)
def test_jedes_beispiel_mit_jedem_verfahren_und_den_raendern(lage, verfahren):
    """Kleinster und größter Anlauf mit dem kleinsten Budget und den meisten bzw. wenigsten Varianten (Eckfälle: n0 = Läufe je Variante, KG mit n0 = 2)."""
    for je, n0, k in ((10, 20, 20), (10, 2, 5)):
        at = AppTest.from_file(APP, default_timeout=300)
        for name, wert in (("lage", lage), ("v", verfahren), ("je", je), ("n0", n0), ("k", k), ("a_v", verfahren), ("a_je", je), ("a_k", k)):
            at.query_params[name] = str(wert)
        at.run()
        assert not at.exception, (lage, verfahren, je, n0, [str(e) for e in at.exception])
        assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("fassung", C.E2_FASSUNGEN)
@pytest.mark.parametrize("n0", C.N0_WERTE)
def test_experiment_2_jede_fassung_mit_jedem_anlauf(fassung, n0):
    at = AppTest.from_file(APP, default_timeout=300)
    at.query_params["b_v"] = fassung
    at.query_params["b_n0"] = str(n0)
    at.run()
    assert not at.exception and not at.error
    if fassung == "kg/student" and n0 == 2:
        finde(at, "nicht definiert")
    else:
        assert any("gleich verteilt" in t and f"n0 = {n0}" in t for _, t in meldungen(at))


def test_kg_student_mit_n0_zwei_wird_offen_auf_drei_gehoben():
    at = _app()
    at.sidebar.selectbox(key="verfahren_wahl").set_value("kg/student").run()
    at.sidebar.select_slider(key="n0_wahl").set_value(2).run()
    assert not at.exception
    assert any("gerechnet wird mit n0 = 3" in c.value for c in at.caption)


def test_stand_schieber_und_pdf():
    at = _app()
    schieber = next(s for s in at.slider if s.key and s.key.startswith("p_stand_"))
    assert schieber.value == 300
    schieber.set_value(50).run()
    assert not at.exception
    assert any("Lauf 51 geht an" in m.value for m in at.markdown)
    at.button(key="pdf_knopf").click().run()
    assert not at.exception
    assert any(d.proto.label.endswith("PDF herunterladen") for d in at.get("download_button"))


def test_runden_schieber_beim_halbieren():
    at = _app()
    at.sidebar.selectbox(key="verfahren_wahl").set_value("halving/runde").run()
    schieber = next(s for s in at.slider if s.key and s.key.startswith("p_runde_"))
    assert schieber.value == 4
    schieber.set_value(1).run()
    assert not at.exception
    assert any("Runde 1 von 4" in m.value for m in at.markdown)


def test_alle_verfahren_sind_in_der_app_erklaert():
    at = _app()
    tabellen = [df.value for df in at.dataframe if "was es tut" in df.value.columns]
    assert len(tabellen) == 1
    assert list(tabellen[0]["Verfahren (Fassung)"]) == [C.VERFAHREN_NAMEN[v] for v in C.VERFAHREN]
    for v in C.VERFAHREN:
        assert C.VERFAHREN_TEXT[v][0] in set(tabellen[0]["was es tut"])
        at.sidebar.selectbox(key="verfahren_wahl").set_value(v).run()
        assert any(c.value == C.VERFAHREN_TEXT[v][0] for c in at.sidebar.caption), v


def test_je_display_gleichung_ein_eigener_block_und_prozent_geschuetzt():
    text = (Path(APP)).read_text(encoding="utf-8")
    formeln = text[text.index('with st.expander("📐 Mathematische Formulierung")'):]
    formeln = formeln[: formeln.index("st.markdown(\"---\")")]
    zeilen = formeln.splitlines()
    assert formeln.count("$$") % 2 == 0
    for zeile in zeilen:
        assert zeile.count("$$") in (0, 1, 2)
        if zeile.count("$$") == 2:
            assert zeile.strip().startswith("$$") and zeile.strip().endswith("$$")
        assert "%" not in zeile or "\\%" in zeile or "$" not in zeile
