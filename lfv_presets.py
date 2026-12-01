"""Permalink (Begrenzen und Einrasten), Presets (Schnellstart in der Seitenleiste) und Zufalls-Seed-Button.

Regler, die je nach Beispiel oder Verfahren ausgeblendet sind (KEPT), behalten ihren Wert in einem eigenen Schlüssel: Permalink und Preset legen ihn nur dort ab,
und `seed_widget` holt ihn unmittelbar vor dem Zeichnen zurück."""

import random
from dataclasses import dataclass

import streamlit as st

import lfv_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple = ()


def _wahl(url, caster, default, options):
    return SettingSpec(url, caster, default, options=tuple(options))


_D = next(iter(C.PRESETS.values()))

SETTING_SPECS = {
    "lage_wahl": _wahl("lage", str, _D["lage"], C.LAGEN),
    "k_wahl": _wahl("k", int, _D["k"], C.K_WERTE),
    "je_wahl": _wahl("je", int, _D["je"], C.JE_WERTE),
    "verfahren_wahl": _wahl("v", str, _D["verfahren"], C.VERFAHREN),
    "n0_wahl": _wahl("n0", int, _D["n0"], C.N0_WERTE),
    "seed_input": SettingSpec("seed", int, _D["seed"], 0, C.SEED_MAX),
    "e1_lage": _wahl("a_lage", str, _D["e1_lage"], C.E1_LAGEN),
    "e1_k": _wahl("a_k", int, _D["e1_k"], C.K_WERTE),
    "e1_je": SettingSpec("a_je", int, _D["e1_je"], C.E1_JE_MIN, C.E1_JE_MAX),
    "e1_verfahren": _wahl("a_v", str, _D["e1_verfahren"], C.VERFAHREN),
    "e2_n0": _wahl("b_n0", int, _D["e2_n0"], C.N0_WERTE),
    "e2_lage": _wahl("b_lage", str, _D["e2_lage"], C.E1_LAGEN),
    "e2_fassung": _wahl("b_v", str, _D["e2_fassung"], C.E2_FASSUNGEN),
    "e3_je": _wahl("c_je", int, _D["e3_je"], C.JE_WERTE),
    "e3_lage": _wahl("c_lage", str, _D["e3_lage"], C.E1_LAGEN),
    "e3_n0": _wahl("c_n0", int, _D["e3_n0"], C.E3_N0),
    "e4_struktur": _wahl("d_s", str, _D["e4_struktur"], C.E4_STRUKTUREN),
    "e4_k": _wahl("d_k", int, _D["e4_k"], C.E4_K),
    "e5_modus": _wahl("f_m", str, _D["e5_modus"], C.E5_MODI),
    "e5_je": _wahl("f_je", int, _D["e5_je"], C.E5_JE),
    "e5_einstellung": _wahl("f_e", str, _D["e5_einstellung"], C.EINSTELLUNGEN),
}
PRESET_KEYS = {
    "lage": "lage_wahl", "k": "k_wahl", "je": "je_wahl", "verfahren": "verfahren_wahl", "n0": "n0_wahl", "seed": "seed_input",
    **{k: k for k in ("e1_lage", "e1_k", "e1_je", "e1_verfahren", "e2_n0", "e2_lage", "e2_fassung", "e3_je", "e3_lage", "e3_n0", "e4_struktur", "e4_k",
                      "e5_modus", "e5_je", "e5_einstellung")},
}
KEPT = {key: f"_kept_{key}" for key in ("k_wahl", "n0_wahl")}


def wert(state_key):
    """Aktueller Wert eines Reglers, auch wenn er gerade ausgeblendet ist."""
    spec = SETTING_SPECS[state_key]
    if state_key in KEPT:
        return st.session_state.get(state_key, st.session_state.get(KEPT[state_key], spec.default))
    return st.session_state.get(state_key, spec.default)


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in KEPT and state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def seed_widget(state_key):
    """Unmittelbar vor einem ausblendbaren Regler: fehlt sein Zustand, kommt der gemerkte (oder der Standard-)Wert."""
    if state_key not in st.session_state:
        st.session_state[state_key] = st.session_state.get(KEPT[state_key], SETTING_SPECS[state_key].default)


def merke(state_key, value):
    st.session_state[KEPT[state_key]] = value


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def einrasten(spec: SettingSpec, roh):
    """Rohwert (aus der Adresszeile) umwandeln und auf Grenzen bzw. die nächste Option bringen; None, wenn unbrauchbar."""
    try:
        value = spec.caster(roh)
    except (ValueError, TypeError, OverflowError):
        return None
    if spec.options:
        if isinstance(spec.options[0], str):
            return value if value in spec.options else None
        return min(spec.options, key=lambda o: abs(float(o) - float(value)))
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf Grenzen und Optionen gebracht."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            value = einrasten(spec, qp[spec.url_param])
            if value is not None:
                st.session_state[KEPT.get(state_key, state_key)] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params():
    """Die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, spec in SETTING_SPECS.items():
            st.query_params[spec.url_param] = str(wert(state_key))
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        value = C.PRESETS[name][key]
        if state_key in KEPT:
            st.session_state[KEPT[state_key]] = value
            st.session_state.pop(state_key, None)          # der Regler nimmt den Wert aus KEPT, sobald er gezeichnet wird
        else:
            st.session_state[state_key] = value


def aktives_preset():
    """Name des Presets, dessen Werte genau den aktuellen Einstellungen entsprechen, sonst None (zustandslos)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(wert(state_key) == preset.get(preset_key_of.get(state_key), spec.default) for state_key, spec in SETTING_SPECS.items()):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
                  type="primary" if aktiv == name else "secondary")


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
