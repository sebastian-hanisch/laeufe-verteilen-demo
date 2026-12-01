"""Permalink: Werte werden begrenzt bzw. auf die nächste Option gebracht; Unbrauchbares wird übergangen."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import lfv_constants as C
import lfv_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.mark.parametrize("key,roh,soll", [
    ("k_wahl", "7", 5), ("k_wahl", "1000", 20), ("je_wahl", "-3", 10), ("n0_wahl", "4", 3), ("e1_je", "99", 30), ("e1_je", "1", 10),
    ("seed_input", "-1", 0), ("seed_input", "12345678", C.SEED_MAX), ("lage_wahl", "lkw_crn", "lkw_crn"), ("lage_wahl", "unsinn", None),
    ("verfahren_wahl", "kg/student", "kg/student"), ("k_wahl", "abc", None), ("e5_je", "45", 30)])
def test_einrasten(key, roh, soll):
    assert P.einrasten(P.SETTING_SPECS[key], roh) == soll


def test_permalink_wird_uebernommen():
    at = AppTest.from_file(APP, default_timeout=300)
    at.query_params["lage"] = "leise"
    at.query_params["k"] = "20"
    at.query_params["je"] = "10"
    at.query_params["v"] = "kg/student"
    at.query_params["n0"] = "2"
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.sidebar.selectbox(key="lage_wahl").value == "leise"
    assert at.sidebar.select_slider(key="k_wahl").value == 20
    assert at.sidebar.select_slider(key="je_wahl").value == 10
    assert at.sidebar.selectbox(key="verfahren_wahl").value == "kg/student"
    assert any("gerechnet wird mit n0 = 3" in c.value for c in at.caption)


def test_zufalls_seed_knopf_aendert_den_seed():
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    vorher = at.sidebar.number_input(key="seed_input").value
    for _ in range(3):
        knopf = next(b for b in at.sidebar.button if "Zufalls-Seed" in b.label)
        knopf.click().run()
        assert not at.exception
    assert at.sidebar.number_input(key="seed_input").value != vorher
