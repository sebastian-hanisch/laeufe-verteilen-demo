"""Die Primäransicht: ein Lauf in jedem Beispiel und mit jedem Verfahren, der unabhängige Prüfer, die Begründungstexte und das PDF."""

import numpy as np
import pytest

import lfv_constants as C
import lfv_evaluation as ev
from lfv_pdf_export import erstelle_pdf, latin1


@pytest.mark.parametrize("lage", C.LAGEN)
@pytest.mark.parametrize("verfahren", C.VERFAHREN)
def test_ein_lauf_ist_gueltig_und_hat_eine_spur(lage, verfahren):
    s = ev.Settings(lage=lage, k=5, je=10, verfahren=verfahren, n0=3, seed=11)
    lauf = ev.ein_lauf(s)
    assert ev.pruefe_ergebnis(lauf.ergebnis, lauf.k, lauf.T, lauf.verfahren) == []
    assert lauf.k == (15 if lage.startswith("lkw") else 5)
    if lauf.verfahren.regel == "halving":
        assert lauf.spur and lauf.spur[-1]["bleibt"].tolist() == [lauf.wahl]
    else:
        n0 = lauf.verfahren.n0
        start = int(lauf.spur[0]["t"]) if lauf.spur else lauf.T
        assert start == (0 if lauf.verfahren.regel == "gleich" else lauf.k * n0)
        n = lauf.spur[0]["n"].copy() if lauf.spur else lauf.ergebnis.n[0].copy()
        for i, schritt in enumerate(lauf.spur):
            assert np.array_equal(schritt["n"], n)
            text = ev.schritt_text(lauf, i)
            assert f"Lauf {schritt['t'] + 1} geht an" in text
            n = n + schritt["zu"]
        assert np.array_equal(n, lauf.ergebnis.n[0])


def test_pruefer_meldet_verletzte_regeln():
    lauf = ev.ein_lauf(ev.Settings())
    e = lauf.ergebnis
    e.n[0, 0] += 1
    assert any("Budget" in f for f in ev.pruefe_ergebnis(e, lauf.k, lauf.T, lauf.verfahren))
    e.n[0, 0] -= 1
    e.wahl[0] = int(np.argmin(e.mittel[0]))
    assert any("größten Mittel" in f for f in ev.pruefe_ergebnis(e, lauf.k, lauf.T, lauf.verfahren))


def test_begruendung_nennt_die_fehlmenge_bei_ocba():
    lauf = ev.ein_lauf(ev.Settings())
    s = lauf.spur[0]
    ziel = int(np.argmax(s["zu"]))
    assert s["fehlmenge"][ziel] == s["fehlmenge"].max()
    assert "größte Fehlmenge" in ev.schritt_text(lauf, 0)


def test_anlauf_beobachtung_nennt_die_wirklich_beste():
    lauf = ev.ein_lauf(ev.Settings(n0=2))
    text = ev.anlauf_beobachtung(lauf)
    assert lauf.namen[lauf.beste] in text and "kein Urteil" in text
    letzte = ev.letzter_lauf(lauf, lauf.beste)
    if letzte is not None and letzte < lauf.T:
        assert f"seit Lauf {letzte} von {lauf.T}" in text


def test_wert_text():
    assert ev.wert_text(0.0227) == "0,0227"
    assert ev.wert_text(3.2e-7) == "3,2 · 10^-7"
    assert ev.wert_text(0.0) == "praktisch 0"


def test_pdf_wird_erzeugt_und_enthaelt_nur_latin1():
    lauf = ev.ein_lauf(ev.Settings(lage="lkw", verfahren="kg/student"))
    daten = erstelle_pdf("Festes Budget: wer bekommt die nächsten Läufe?", [("Beispiel", "Lkw – „Test“ €")], lauf, "Gewählt **V1** → fertig")
    assert daten[:5] == b"%PDF-" and len(daten) > 1500
    assert latin1("„a“ – € → δ **x**") == '"a" - EUR -> delta x'
