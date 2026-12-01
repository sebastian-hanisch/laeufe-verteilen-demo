"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben.

Die Hervorhebung ist zustandslos (`aktives_preset` vergleicht jeden Regler aus SETTING_SPECS mit dem Preset). Die Tests stellen sicher, dass
wirklich JEDER Regler der Seite (Seitenleiste und Experimente) dort steht: sonst bliebe das Preset trotz Änderung markiert."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import lfv_constants as C
import lfv_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")
SCHRITT_REGLER = ("p_stand_", "p_runde_")        # Abspielregler der Primäransicht: keine Einstellung, nur eine Stelle im Lauf


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    """Button-Typ je Preset-Name (die Preset-Buttons der Seitenleiste)."""
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} wird nicht gezeichnet")


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value


def test_beim_start_ist_genau_das_erste_preset_hervorgehoben():
    typen = _typen(_app())
    assert [name for name, typ in typen.items() if typ == "primary"] == [next(iter(C.PRESETS))]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es_im_naechsten_lauf(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]


@pytest.mark.parametrize("preset", ["Beste knapp vorn", "Lkw-Abfertigung"])
def test_jeder_regler_der_seite_steht_in_setting_specs(preset):
    at = _app()
    at.sidebar.button(key=f"preset_{preset}").click().run()
    assert not at.exception
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at, art) if w.key and not w.key.startswith(SCHRITT_REGLER)}
    fehlt = schluessel - set(P.SETTING_SPECS)
    assert not fehlt, f"Regler {sorted(fehlt)} fehlen in SETTING_SPECS: ihre Änderung hebt das aktive Preset nicht auf"


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    erstes = next(iter(C.PRESETS))
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [erstes]
    spec = P.SETTING_SPECS[state_key]
    regler = _regler(at, state_key)
    if spec.options:
        neu = next(o for o in spec.options if o != regler.value)
    else:
        neu = spec.hi if regler.value != spec.hi else spec.lo
    regler.set_value(neu).run()
    assert not at.exception, [str(e) for e in at.exception]
    markiert = [n for n, typ in _typen(at).items() if typ == "primary"]
    assert erstes not in markiert
    for n in markiert:
        assert C.PRESETS[n][next(k for k, s in P.PRESET_KEYS.items() if s == state_key)] == neu
    at.sidebar.button(key=f"preset_{erstes}").click().run()
    assert _typen(at)[erstes] == "primary"


def test_ausgeblendete_regler_behalten_ihren_wert():
    at = _app()
    at.sidebar.select_slider(key="k_wahl").set_value(20).run()
    at.sidebar.select_slider(key="n0_wahl").set_value(10).run()
    at.sidebar.selectbox(key="lage_wahl").set_value("lkw").run()
    at.sidebar.selectbox(key="verfahren_wahl").set_value("halving/runde").run()
    assert not at.exception
    assert "k_wahl" not in {w.key for w in at.select_slider} and "n0_wahl" not in {w.key for w in at.select_slider}
    at.sidebar.selectbox(key="lage_wahl").set_value("unguenstig").run()
    at.sidebar.selectbox(key="verfahren_wahl").set_value("ocba/eigen").run()
    assert at.sidebar.select_slider(key="k_wahl").value == 20
    assert at.sidebar.select_slider(key="n0_wahl").value == 10


def test_preset_setzt_alle_regler():
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        for key, wert in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
            if spec.options:
                assert wert in spec.options, (name, key, wert)
            else:
                assert spec.lo <= wert <= spec.hi, (name, key, wert)
    assert len({tuple(sorted(p.items())) for p in C.PRESETS.values()}) == len(C.PRESETS)
    assert set(C.PRESET_HELP) == set(C.PRESETS)
