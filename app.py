# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
"""Festes Budget: wer bekommt die nächsten Läufe? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein festes Budget an Simulationsläufen wird auf endlich viele Varianten verteilt: gleich oder nach Zwischenstand (OCBA, Knowledge Gradient, Top-Two,
Sequential Halving). Die Demo zeigt eine Auswahl Lauf für Lauf, rechnet 200 Auswahlen live und stellt vorgerechnete Messungen daneben, auch an einer
simulierten Lkw-Abfertigung mit unabhängigen und mit gemeinsamen Zufallszahlen.

Lauffähig mit: streamlit run app.py
"""

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import numpy as np
import pandas as pd
import streamlit as st

import lfv_constants as C
import lfv_core as K
import lfv_evaluation as ev
import lfv_zellen as P
import lfv_vorrat as W
from lfv_format import anteil, aufzaehlung, ganz, vorzeichen, zahl
from lfv_layout import dunkles_design, kopf_css
from lfv_pdf_export import erstelle_pdf
from lfv_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    merke,
    randomize_seed,
    seed_widget,
    sidebar_presets,
    sync_query_params,
    wert,
)
from lfv_visualization import build_e1_laeufe, build_e2, build_e3, build_e4, build_e5, build_korrelation, build_stand

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Festes Budget: wer bekommt die nächsten Läufe? – Sebastian Hanisch", layout="wide")

GITHUB = "https://github.com/sebastian-hanisch/"


@st.cache_data(show_spinner=False)
def _lauf(settings):
    return ev.ein_lauf(settings)


@st.cache_data(show_spinner=False)
def _e1(lage, k, je, verfahren, seed):
    return ev.e1_rechnen(lage, k, je, verfahren, seed)


@st.cache_data(show_spinner=False)
def _e2_lauf(lage, fassung, n0, seed):
    """Eine Auswahl mit k = 10 und 30 Läufen je Variante (Experiment 2)."""
    mu, sigma = ev.A.aufgabe(lage, 10, 1, seed)
    regel, f = fassung.split("/")
    v = K.Verfahren(regel, f, n0)
    erg = K.lauf(v, ev.A.FormQuelle(mu, sigma, seed), 1, 10, 300, seed=seed, spur=True)
    return ev.Lauf([f"V{i + 1}" for i in range(10)], mu[0], False, 10, 300, v, erg, erg.spur, [])


@st.cache_data(show_spinner=False)
def _korrelation(modus):
    return ev.vorrat().korrelation(modus)


def _tabelle(df):
    st.dataframe(df, hide_index=True, width="stretch")


def _verdikt(paar):
    art, text = paar
    getattr(st, art)(text)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in lfv_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("⚖️ Festes Budget: wer bekommt die nächsten Läufe?")
st.markdown(
    """
Eine Simulation liefert zu jeder Variante nur **verrauschte Läufe**, und es sind nur **so viele Läufe bezahlt**. Man kann sie gleich verteilen oder nach dem **Zwischenstand** dorthin lenken, wo sie die Wahl am ehesten verbessern.
Diese Demo vergleicht dafür **OCBA**, **Knowledge Gradient**, **Top-Two** und **Sequential Halving** mit der Gleichverteilung. Für die Aufgaben hier sagt **keines** davon eine Trefferquote zu.
Unten folgen eine Auswahl Lauf für Lauf, die **Kernfrage**, fünf Experimente, der Abschnitt **🚧 Wo die Annahmen enden**, der Expander **🔧 Alle Aufgaben im Vergleich** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/wer-bekommt-die-naechsten-laeufe-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Eine Simulation liefert zu jeder Variante nur verrauschte Läufe, und die Zahl der Läufe ist begrenzt. Man kann sie gleich verteilen. Oder man schaut nach einem **Anlauf** auf den Zwischenstand und gibt die nächsten Läufe den Varianten, die noch im Rennen sind: nah an der Führenden oder stark schwankend. Dafür gibt es bekannte Verfahren. Die Falle: Nach sehr wenigen Läufen kann eine gute Variante zufällig schwach und zugleich verlässlich aussehen und bekommt dann kaum noch etwas. Die Demo vergleicht die Verfahren mit der Gleichverteilung. Für ihre Aufgaben sagt keines eine Trefferquote zu.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/wer-bekommt-die-naechsten-laeufe-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert das Verteilen", expanded=True):
    st.markdown(
        """
1. **Budget T festlegen:** so viele Läufe über alle Varianten zusammen („30 je Variante“ heißt T = 30 · k).
2. **Anlauf:** jede Variante bekommt zuerst n0 Läufe, damit Mittel und Streuung geschätzt werden können (bei Sequential Halving übernimmt das die erste Runde).
3. **Verteilen:** die übrigen Läufe gehen einzeln oder rundenweise dorthin, wo die Regel des Verfahrens sie hinschickt.
4. **Wählen:** am Ende gewinnt die Variante mit dem größten Mittel (an der Lkw-Abfertigung: den kleinsten mittleren Kosten); bei Sequential Halving die letzte übrig gebliebene.

**Gemessen wird** die **PCS** (probability of correct selection, Wahrscheinlichkeit der richtigen Wahl), an der Lkw-Abfertigung die **erwarteten Opportunitätskosten** (EOC): wie viel die gewählte Variante im Mittel schlechter ist als die beste. **PGS(δ)** (probability of good selection) ist die Wahrscheinlichkeit, eine Variante **weniger als δ** hinter der besten zu wählen.
"""
    )
    _tabelle(pd.DataFrame(
        [(C.VERFAHREN_NAMEN[v], C.VERFAHREN_TEXT[v][0], C.VERFAHREN_TEXT[v][1], C.VERFAHREN_TEXT[v][2]) for v in C.VERFAHREN],
        columns=["Verfahren (Fassung)", "was es tut", "Zusage", "Anlauf"]))
    st.caption("Weitere Fassungen in den vorgerechneten Tabellen: " + " ".join(f"**{n}:** {t}" for n, t in C.WEITERE_TEXT.items()))
    st.caption("Nicht gebaut: Verfahren für den anderen Rahmen mit **fester Sicherheit** (etwa Track-and-Stop nach Garivier und Kaufmann), die Wert-der-Information-Verfahren "
               "von Chick und Inoue und Expected Improvement.")

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Beispiel für die Auswahl oben**")
    lage = st.selectbox("Beispiel", C.LAGEN, format_func=lambda x: C.LAGE_NAMEN[x], key="lage_wahl")
    st.caption(C.LAGE_KURZ[lage])
    if not lage.startswith("lkw"):
        seed_widget("k_wahl")
        merke("k_wahl", st.select_slider("Varianten k", C.K_WERTE, key="k_wahl"))
    st.select_slider("Läufe je Variante (Budget = k × diese Zahl)", C.JE_WERTE, key="je_wahl")
    st.markdown("**Verfahren**")
    verfahren = st.selectbox("Verfahren und Fassung", C.VERFAHREN, format_func=lambda x: C.VERFAHREN_NAMEN[x], key="verfahren_wahl")
    st.caption(C.VERFAHREN_TEXT[verfahren][0])
    if verfahren in C.MIT_N0:
        seed_widget("n0_wahl")
        merke("n0_wahl", st.select_slider("n0: Läufe je Variante im Anlauf", C.N0_WERTE, key="n0_wahl"))
    st.number_input("Zufalls-Seed", 0, C.SEED_MAX, key="seed_input", step=1)
    st.button("🎲 Neuen Zufalls-Seed ziehen", width="stretch", on_click=randomize_seed)

sync_query_params()

settings = ev.Settings(lage=wert("lage_wahl"), k=int(wert("k_wahl")), je=int(wert("je_wahl")), verfahren=wert("verfahren_wahl"), n0=int(wert("n0_wahl")),
                       seed=int(wert("seed_input")))
tab = ev.tabellen()
vorrat = ev.vorrat()


def _pool_satz(modus):
    v = vorrat.verschiebung[modus]
    art = "mit gemeinsamen Zufallszahlen, je Zweck ein eigener Strom" if modus == "gemeinsam" else "jede Schicht mit eigenen Zufallszahlen"
    return (f"Vorrat: 40 000 simulierte Schichten je Verteilung ({art}), **jede Spalte auf die exakte Wahrheit verschoben** (größte Verschiebung "
            f"{zahl(float(np.abs(v).max()), 2)} Kosteneinheiten); gezogen wird mit Zurücklegen.")


def _stand_zeigen(lauf, key_vorsatz):
    """Lauf für Lauf (bzw. Runde für Runde) durch eine Auswahl."""
    e = lauf.ergebnis
    wahr = lauf.anzeige(lauf.wahr)
    if lauf.verfahren.regel == "halving":
        runden = len(lauf.spur)
        r = st.slider("Stand nach Runde", 1, runden, runden, key=f"{key_vorsatz}_runde_{runden}")
        s = lauf.spur[r - 1]
        dabei = [lauf.namen[i] for i in s["dabei"]]
        bleibt = [lauf.namen[i] for i in s["bleibt"]]
        st.markdown(f"**Runde {r} von {runden}:** {len(dabei)} Varianten, je {s['laeufe_neu']} neue Läufe. Weiter: **{aufzaehlung(bleibt)}**; "
                    f"ausgeschieden: {aufzaehlung([n for n in dabei if n not in bleibt]) or 'keine'}.")
        if lauf.verfahren.fassung == "runde":
            st.caption("Die Rangfolge der Runde zählt nur die Läufe dieser Runde; das Diagramm zeigt darunter die Mittel aller Läufe.")
        n, mittel = s["n"], lauf.anzeige(s["mittel"])
        ende = r == runden
        st.plotly_chart(build_stand(lauf.namen, n, mittel, wahr, lauf.beste, None, lauf.wahl if ende else None), width="stretch", key=f"{key_vorsatz}_chart")
        return n, mittel, ende
    anfang = int(lauf.spur[0]["t"]) if lauf.spur else lauf.T
    if anfang < lauf.T:
        t = st.slider("Stand nach so vielen Läufen", anfang, lauf.T, lauf.T, key=f"{key_vorsatz}_stand_{anfang}_{lauf.T}")
    else:
        t = lauf.T
    if t < lauf.T:
        s = lauf.spur[t - anfang]
        naechste = int(np.argmax(s["zu"]))
        st.markdown(ev.schritt_text(lauf, t - anfang))
        n, mittel = s["n"], lauf.anzeige(s["mittel"])
        st.plotly_chart(build_stand(lauf.namen, n, mittel, wahr, lauf.beste, naechste), width="stretch", key=f"{key_vorsatz}_chart")
        return n, mittel, False
    n, mittel = e.n[0], lauf.anzeige(e.mittel[0])
    st.plotly_chart(build_stand(lauf.namen, n, mittel, wahr, lauf.beste, None, lauf.wahl), width="stretch", key=f"{key_vorsatz}_chart")
    return n, mittel, True


# --- Primäransicht: eine Auswahl Lauf für Lauf --------------------------------------------------------------------------------------------------
st.markdown("## 🎯 Eine Auswahl, Lauf für Lauf")
with st.spinner("Auswahl rechnet …"):
    lauf = _lauf(settings)
fehler = ev.pruefe_ergebnis(lauf.ergebnis, lauf.k, lauf.T, lauf.verfahren)
if fehler:
    st.error("Das Ergebnis verletzt eine Regel des Verfahrens: " + "; ".join(fehler))
for h in lauf.hinweise:
    st.caption("ℹ️ " + h)
wahr = lauf.anzeige(lauf.wahr)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Gewählt", lauf.namen[lauf.wahl], delta="die beste" if lauf.wahl == lauf.beste else "nicht die beste", delta_color="off")
m2.metric("Wahre Kosten der gewählten" if lauf.lkw else "Wahrer Wert der gewählten", zahl(wahr[lauf.wahl]),
          delta="beste" if lauf.abstand == 0 else f"{zahl(lauf.abstand)} schlechter als die beste", delta_color="off")
m3.metric("Verbrauchte Läufe", ganz(lauf.ergebnis.n[0].sum()), delta=f"Budget {ganz(lauf.T)}", delta_color="off")
m4.metric("Läufe der wirklich besten", ganz(lauf.ergebnis.n[0, lauf.beste]), delta=f"gleich verteilt wären es {ganz(lauf.T / lauf.k)}", delta_color="off")
_verdikt(ev.verdict_lauf(lauf.namen[lauf.wahl], lauf.wahl == lauf.beste, lauf.abstand, lauf.lkw, lauf.namen[lauf.beste]))
stand_n, stand_mittel, am_ende = _stand_zeigen(lauf, "p")
st.caption("Dunkelgrün: die wirklich beste Variante. Rot: die Variante, die den nächsten Lauf bekommt, am Ende die gewählte (rot geht vor grün). Strich: "
           + ("erwartete Kosten (kleiner ist besser)." if lauf.lkw else "wahrer Wert (größer ist besser).")
           + (" " + _pool_satz("gemeinsam" if settings.lage == "lkw_crn" else "unabhaengig") if lauf.lkw else ""))
_tabelle(pd.DataFrame({
    "Variante": lauf.namen,
    "Läufe": [int(v) for v in stand_n],
    "Zwischenmittel" if not am_ende else "Mittel": ["-" if v != v else zahl(v, 3) for v in stand_mittel],
    "wahre Kosten" if lauf.lkw else "wahrer Wert": [zahl(v, 3) for v in wahr],
    "gewählt": ["✓" if am_ende and i == lauf.wahl else "" for i in range(lauf.k)],
}))
if st.button("📄 PDF erstellen", key="pdf_knopf"):
    einstellungen = [("Beispiel", C.LAGE_NAMEN[settings.lage]), ("Varianten", str(lauf.k)), ("Budget", f"{lauf.T} Läufe"),
                     ("Verfahren", P.name(lauf.verfahren.schluessel)), ("Zufalls-Seed", str(settings.seed))]
    verdikt = ev.verdict_lauf(lauf.namen[lauf.wahl], lauf.wahl == lauf.beste, lauf.abstand, lauf.lkw, lauf.namen[lauf.beste])[1]
    st.session_state["pdf"] = (settings, erstelle_pdf("Festes Budget: wer bekommt die nächsten Läufe?", einstellungen, lauf, verdikt))
if st.session_state.get("pdf") and st.session_state["pdf"][0] == settings:
    st.download_button("📥 PDF herunterladen", st.session_state["pdf"][1], file_name="laeufe-verteilen.pdf", mime="application/pdf", key="pdf_download")

st.markdown("---")

# --- Kernfrage ------------------------------------------------------------------------------------------------------------------------------------
st.markdown("## ❓ Kernfrage: Holt das Verteilen nach Zwischenstand mehr als die Gleichverteilung?")
st.markdown("Vorgerechnet über **45 Aufgaben**: 42 synthetische (k = 5, 20 und 100; verschiedene Lagen, Streuungen und Rauschformen) und drei an der "
            "Lkw-Abfertigung mit unabhängigen Läufen. Alle Fassungen stehen **fest** (Anlauf n0 = 5, wo das Verfahren einen hat); sie wurden nicht nach der Aufgabe gewählt.")
kern_schluessel = {"gleich": P.GLEICH, "halving/runde": "halving/runde/0", "halving/alle": "halving/alle/0"}.get(settings.verfahren, settings.verfahren + "/5")
zk = ev.zaehle(tab, kern_schluessel)
if settings.verfahren != "gleich" and not zk["fehlt"]:
    k1, k2, k3 = st.columns(3)
    k1.metric("vor gleich verteilt", f"{len(zk['vorn'])} von 45")
    k2.metric("dahinter", f"{len(zk['hinten'])} von 45")
    k3.metric("offen nach dieser Zählweise", f"{len(zk['offen'])} von 45")
if zk["fehlt"] and settings.verfahren != "gleich":
    st.info(f"{P.name(kern_schluessel, mit_n0=False)} ist nicht über alle 45 Aufgaben gemessen.")
else:
    _verdikt(ev.verdict_kern(P.name(kern_schluessel), zk, settings.verfahren == "gleich"))
if zk["hinten"]:
    st.caption("Dahinter: " + "; ".join(ev.zellen_name(z) for z in zk["hinten"]) + ".")

st.markdown("---")

# --- Experiment 1 -----------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 1: Lohnt sich das Verteilen hier?")
st.markdown("200 Auswahlen live, jede einmal mit dem Verfahren und einmal gleich verteilt **auf denselben Läufen** (gepaart). Daneben die vorgerechnete Zelle mit "
            "10 000 Auswahlen, wo es sie gibt. Verfahren mit Anlauf rechnen hier mit n0 = 5.")
a1, a2, a3, a4 = st.columns(4)
e1_lage = a1.selectbox("Lage", C.E1_LAGEN, format_func=lambda x: C.E1_LAGE_NAMEN[x], key="e1_lage")
e1_k = a2.select_slider("Varianten k", C.K_WERTE, key="e1_k")
e1_je = a3.slider("Läufe je Variante", *bounds("e1_je"), key="e1_je")
e1_verfahren = a4.selectbox("Verfahren und Fassung", C.VERFAHREN, format_func=lambda x: C.VERFAHREN_NAMEN[x], key="e1_verfahren")
st.caption(C.VERFAHREN_TEXT[e1_verfahren][0])
with st.spinner("200 Auswahlen (bis etwa 2 Sekunden) …"):
    r1 = _e1(e1_lage, e1_k, e1_je, e1_verfahren, settings.seed)
for h in r1["hinweise"]:
    st.caption("ℹ️ " + h)
name1 = P.name(r1["verfahren"].schluessel, kurz=True)
b1, b2, b3, b4 = st.columns(4)
b1.metric(f"PCS {name1}", anteil(r1["pcs_x"]), delta=f"± {zahl(100 * r1['se_x'], 1)} Punkte", delta_color="off")
b2.metric("PCS gleich verteilt", anteil(r1["pcs_g"]), delta=f"± {zahl(100 * r1['se_g'], 1)} Punkte", delta_color="off")
b3.metric(f"EOC {name1}", zahl(r1["eoc_x"], 3), delta="in Streuungen eines Laufs", delta_color="off")
b4.metric("EOC gleich verteilt", zahl(r1["eoc_g"], 3))
if e1_lage == "unguenstig":
    st.caption(f"Exakt (ohne Zufall) trifft die Gleichverteilung mit {e1_je} Läufen je Variante in "
               f"{anteil(K.pcs_gleich_exakt([0.5] + [0.0] * (e1_k - 1), 1.0, e1_je))}.")
gef = ev.e1_gefroren(tab, e1_lage, e1_k, e1_je, r1["verfahren"].schluessel)
_verdikt(ev.verdict_e1(name1, r1["M"], r1["pcs_x"], r1["pcs_g"], r1["d"], r1["se_d"], ist_gleich=r1["verfahren"].regel == "gleich",
                       ohne_verteilen=r1["verfahren"].regel in ("ocba", "kg", "toptwo") and r1["verfahren"].n0 >= e1_je, gefroren=gef))
st.plotly_chart(build_e1_laeufe(r1["laeufe_x"], r1["laeufe_g"], name1), width="stretch", key="e1_chart")
st.caption("Verteilung der Läufe: im Mittel der 200 Auswahlen, geordnet nach dem wahren Rang der Variante."
           + (" Bei gestreuten Mitteln ist die Lage in jeder Auswahl eine andere." if e1_lage == "gestreut" else " In dieser Lage sind alle Varianten außer der ersten gleich gut."))

st.markdown("---")

# --- Experiment 2 -----------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 2: Die Falle, der zu kurze Anlauf")
st.markdown("**Die Falle:** Wer mit sehr wenigen Läufen je Variante startet, schätzt die Streuungen schlecht und kann eine Variante früh abschreiben. "
            "Vorgerechnet: k = 10, 30 Läufe je Variante, 10 000 Auswahlen je Punkt.")
c1, c2, c3 = st.columns(3)
e2_n0 = c1.select_slider("n0 (Läufe je Variante im Anlauf)", C.N0_WERTE, key="e2_n0")
e2_lage = c2.selectbox("Lage", C.E1_LAGEN, format_func=lambda x: C.E1_LAGE_NAMEN[x], key="e2_lage")
e2_fassung = c3.selectbox("Fassung", C.E2_FASSUNGEN, format_func=lambda x: C.E2_FASSUNG_NAMEN[x], key="e2_fassung")
st.caption(C.VERFAHREN_TEXT[e2_fassung][0] + (" Hier mit n0 Läufen je Variante Vorlauf." if e2_fassung == "halving/alle" else ""))
reihen = {}
for f in C.E2_FASSUNGEN:
    kurve, gleich_e = ev.e2_kurve(tab, e2_lage, f)
    reihen[f] = [(n, e["pcs"]) for n, e in kurve]
st.plotly_chart(build_e2(reihen, gleich_e["pcs"], e2_fassung, e2_n0), width="stretch", key="e2_chart")
schluessel2 = ev.e2_schluessel(e2_fassung, e2_n0)
zellen2 = tab["zellen"][P.syn(10, 30, e2_lage)]["methoden"]
eintrag2 = zellen2.get(schluessel2) if schluessel2 else None
werte2 = [w for _, w in reihen[e2_fassung]]
_verdikt(ev.verdict_e2(C.E2_FASSUNG_NAMEN[e2_fassung], e2_n0, eintrag2, zellen2[P.GLEICH], (min(werte2), max(werte2))))

st.caption("Eine Rechnung dazu: Bei 8,0 % aller Anläufe aus zwei Läufen liegt die geschätzte Streuung einer Variante unter einem Zehntel der wahren; bei "
           "10 Varianten trifft das in 56 % der Auswahlen mindestens eine. Mit fünf Läufen sind es 0,02 % je Variante. In der OCBA-Formel sinkt bei einer Variante, deren "
           "Streuung auf ein Zehntel unterschätzt ist, das Gewicht S²/d² auf ein Hundertstel (der Sollanteil ist dieses Gewicht geteilt durch die Summe aller Gewichte). "
           "Dass das die Verluste in den Kurven erklärt, ist eine Deutung.")
st.markdown("**Über die 32 festen Aufgaben** (k = 5, 20, 100; je vier Lagen): in wie vielen lag die Fassung hinter der Gleichverteilung?")
uebersicht = []
for fassung, n0s in (("ocba/eigen", (2, 3, 5)), ("ocba/gepoolt", (2,)), ("kg/eingesetzt", (2, 3, 5)), ("kg/student", (3, 5)),
                     ("toptwo/normal", (2, 3, 5)), ("toptwo/t", (3, 5))):
    zeile = {"Fassung": P.name(f"{fassung}/2", mit_n0=False)}
    for n0 in (2, 3, 5):
        if n0 in n0s:
            z = ev.zaehle(tab, f"{fassung}/{n0}", P.FEST32)
            zeile[f"n0 = {n0}"] = f"{len(z['hinten'])} von {32 - len(z['fehlt'])}"
        else:
            zeile[f"n0 = {n0}"] = "nicht definiert" if (fassung == "kg/student" and n0 == 2) else "nicht gemessen"
    uebersicht.append(zeile)
_tabelle(pd.DataFrame(uebersicht))
st.caption("Hinter: gepaart mehr als 2 Standardfehler und mindestens 0,005 in der Trefferquote. Gepoolte Varianz hilft, wo die Streuungen gleich sind; in den "
           "Aufgaben mit ungleichen Streuungen ist ihre Annahme falsch. Die zitierte OCBA-Prozedur verlangt n0 ≥ 5; n0 = 2 und 3 liegen außerhalb dieser "
           "Vorgabe.")
if e2_fassung in ("ocba/eigen", "ocba/gepoolt", "kg/eingesetzt", "kg/student", "toptwo/t") and e2_n0 in (2, 3, 5):
    s_ueb = f"{e2_fassung}/{e2_n0}"
    z = ev.zaehle(tab, s_ueb, P.FEST32)
    if len(z["fehlt"]) == 0:
        _verdikt(ev.verdict_e2_uebersicht(P.name(f"{e2_fassung}/{e2_n0}", mit_n0=False), e2_n0, len(z["hinten"]), 32))
    else:
        st.info(f"{P.name(s_ueb)} ist nicht über die 32 Aufgaben gemessen.")
elif e2_n0 not in (2, 3, 5):
    st.caption("Über die 32 Aufgaben ist nur mit n0 = 2, 3 und 5 gemessen.")

st.markdown("**Eine Auswahl dazu, live** (k = 10, 30 je Variante, Zufalls-Seed aus der Seitenleiste)")
if schluessel2 is None:
    st.info("Die Student-Fassung ist mit n0 = 2 nicht definiert.")
else:
    with st.spinner("Auswahl rechnet …"):
        l2 = _e2_lauf(e2_lage, e2_fassung, e2_n0, settings.seed)
    if l2.verfahren.regel == "halving":
        raus = next((s["runde"] for s in l2.spur if l2.beste not in s["bleibt"]), None)
        st.markdown(f"Die wirklich beste Variante {l2.namen[l2.beste]} " + ("blieb bis zum Schluss." if raus is None else f"schied in Runde {raus} aus.")
                    + f" Gewählt wurde {l2.namen[l2.wahl]}. Das ist eine Beobachtung an dieser einen Auswahl, kein Urteil.")
    else:
        st.markdown(ev.anlauf_beobachtung(l2) + f" Gewählt wurde {l2.namen[l2.wahl]}.")
    st.dataframe(pd.DataFrame({"Variante": l2.namen, "Läufe": [int(v) for v in l2.ergebnis.n[0]],
                               "Mittel": [zahl(v, 3) for v in l2.ergebnis.mittel[0]], "wahrer Wert": [zahl(v, 3) for v in l2.wahr]}),
                 hide_index=True, width="stretch")

st.markdown("---")

# --- Experiment 3 -----------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 3: Hilft mehr Budget jedem gleich?")
st.markdown("k = 10, vorgerechnet mit 10 000 Auswahlen je Punkt. Zwischen den fünf Budgets wird nicht interpoliert.")
d1, d2, d3 = st.columns(3)
e3_je = d1.select_slider("Läufe je Variante", P.BUDGET_RASTER, key="e3_je")
e3_lage = d2.selectbox("Lage", C.E1_LAGEN, format_func=lambda x: C.E1_LAGE_NAMEN[x], key="e3_lage")
e3_n0 = d3.radio("n0", C.E3_N0, key="e3_n0", horizontal=True)
kurven = [P.GLEICH, f"ocba/eigen/{e3_n0}", "kg/student/5" if e3_n0 == 5 else "kg/eingesetzt/2", f"toptwo/t/{e3_n0}", "halving/runde/0"]
reihen3 = {s: [(tk, x["pcs"]) for tk, x, _ in ev.e3_zeilen(tab, e3_lage, s)] for s in kurven}
st.plotly_chart(build_e3(reihen3, e3_je, f"ocba/eigen/{e3_n0}"), width="stretch", key="e3_chart")
if e3_n0 == 2:
    st.caption("Bei n0 = 2 ist die Student-Fassung des Knowledge Gradient nicht definiert; gezeigt wird die Fassung mit eingesetzter Varianz. Sequential Halving hat kein n0.")
zeile3 = tab["zellen"][P.syn(10, e3_je, e3_lage)]["methoden"]
_tabelle(pd.DataFrame([{
    "Verfahren": P.name(s), "PCS": zahl(zeile3[s]["pcs"], 3),
    "gegen gleich verteilt (gepaart)": "-" if s == P.GLEICH else f"{vorzeichen(zeile3[s]['d_pcs'], 3)} ± {zahl(zeile3[s]['se_d_pcs'], 3)}",
} for s in kurven]))
rand = ev.e3_rand(tab) if (e3_lage == "unguenstig" and e3_n0 == 5) else None
_verdikt(ev.verdict_e3("OCBA", e3_n0, e3_lage, ev.e3_zeilen(tab, e3_lage, f"ocba/eigen/{e3_n0}"), rand))
st.caption("Für OCBA und zwei Abwandlungen mit festem n0 zeigen Wu und Zhou (2018, Satz 3.1), dass die Fehlwahlquote bei wachsendem Budget nur langsamer als "
           "exponentiell fällt, für beliebig viele Varianten mit paarweise verschiedenen Mitteln (unabhängige Normalläufe). Die ungünstigste Lage (alle Verfolger gleich) "
           "erfüllt diese Voraussetzung nicht, und die hier gerechnete Zuteilung ist nicht genau eine der drei Fassungen. Ob der Satz die Kurve erklärt, ist eine Deutung "
           "und hier nicht geprüft.")

st.markdown("---")

# --- Experiment 4 -----------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 4: Wer vorn liegt, hängt an den Streuungen")
st.markdown("Beste 0,5 vorn, 30 Läufe je Variante. **Beste laut:** ihre Läufe streuen mit 2, die anderen mit 0,5; **beste leise** umgekehrt. "
            "Immer **Standard** (OCBA n0 = 5, KG Student und Top-Two t mit n0 = 5, Halving je Runde) **und abgestimmt** (je Verfahren eine Fassung aus einem Raster, "
            "gewählt auf einem getrennten Zufalls-Seed, gemessen auf dem Mess-Seed). Schraffiert: gepoolte Varianz, deren Annahme in der Lage falsch ist.")
f1, f2 = st.columns(2)
e4_struktur = f1.radio("Streuungen", C.E4_STRUKTUREN, format_func=lambda x: C.E4_NAMEN[x], key="e4_struktur", horizontal=True)
e4_k = f2.radio("Varianten k", C.E4_K, key="e4_k", horizontal=True)
z4 = P.syn(e4_k, 30, e4_struktur)
meth4 = tab["zellen"][z4]["methoden"]
wahl4 = tab["abgestimmt"][z4]
std4 = dict(zip(P.FAMILIEN, P.VOREINSTELLUNGEN))
gruppen4 = [(fam, std4[fam], meth4[std4[fam]]["pcs"], wahl4[fam], meth4[wahl4[fam]]["pcs"]) for fam in P.FAMILIEN]
falsch4 = {s for s in wahl4.values() if P.gepoolt(s) and not P.annahme_gleiche_streuung_gilt(z4)}
st.plotly_chart(build_e4(gruppen4, meth4[P.GLEICH]["pcs"], falsch4), width="stretch", key="e4_chart")
_tabelle(pd.DataFrame([{
    "Verfahren": P.KURZ_REGEL[fam], "Standard": f"{zahl(a, 3)} ± {zahl(meth4[s]['se_pcs'], 3)}",
    "abgestimmte Fassung": ev.anzeige_name(t, z4), "abgestimmt": f"{zahl(b, 3)} ± {zahl(meth4[t]['se_pcs'], 3)}",
} for fam, s, a, t, b in gruppen4]))
st.caption(f"Gleich verteilt: {zahl(meth4[P.GLEICH]['pcs'], 3)} (exakt "
           f"{zahl(K.pcs_gleich_exakt([0.5] + [0.0] * (e4_k - 1), [ {'laut': 2.0, 'leise': 0.5, 'unguenstig': 1.0}[e4_struktur]] + [ {'laut': 0.5, 'leise': 2.0, 'unguenstig': 1.0}[e4_struktur]] * (e4_k - 1), 30), 3)}). "
           f"{ganz(tab['zellen'][z4]['M'])} Auswahlen je Balken. Mit Standardfehler: ein Standardfehler.")
oben4, unter4, knapp4 = ev.e4_auswertung(tab, z4, "abgestimmt")
_verdikt(ev.verdict_e4(oben4, unter4, "abgestimmt", knapp4))
oben4s = ev.e4_auswertung(tab, z4, "standard")[0]
st.caption("Nur unter den Standardfassungen und der Gleichverteilung: "
           + (f"{oben4s[0]} führt." if len(oben4s) == 1 else f"{aufzaehlung(oben4s)} liegen gleichauf."))

st.markdown("---")

# --- Experiment 5 -----------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 5: Lkw-Abfertigung, unabhängig oder mit gemeinsamen Zufallszahlen")
st.markdown("Drei Stufen (Einfahrt, Prüfung, Laderampe) mit Plätzen 12, 8 und 8; 18 Lkw je Stunde, je Arbeitskraft 12, 8 und 6 Bedienungen je Stunde; eine "
            "8-Stunden-Schicht ab leerem Gate. Gewählt wird unter den **15** Verteilungen von 10 Arbeitskräften mit mindestens 2 je Stufe. Kosten je Schicht: "
            "Lkw-Stunden plus 3 je an der vollen Einfahrt abgewiesenem Lkw. Die erwarteten Kosten sind **exakt** bekannt (instationäre Markov-Kette). Weil die zwei "
            f"besten Verteilungen nur {zahl(float(np.sort(vorrat.wahrheit)[1] - vorrat.wahrheit.min()), 2)} auseinanderliegen, ist die **Kennzahl hier die EOC**, daneben PGS(2).")
g1, g2, g3 = st.columns(3)
e5_modus = g1.radio("Läufe", C.E5_MODI, format_func=lambda x: C.E5_MODUS_NAMEN[x], key="e5_modus")
e5_je = g2.radio("Läufe je Verteilung", C.E5_JE, key="e5_je", horizontal=True)
e5_einstellung = g3.radio("Einstellung", C.EINSTELLUNGEN, format_func=lambda x: C.EINSTELLUNG_NAMEN[x], key="e5_einstellung", horizontal=True)
if e5_modus == "gemeinsam":
    st.markdown("**Gemeinsame Zufallszahlen, je Zweck ein eigener Strom:** Je Schicht gibt es je einen Strom für Ankünfte, Einfahrt, Prüfung und Rampe. Die k-te "
                "begonnene Bedienung einer Stufe bekommt die k-te Zahl des Stroms dieser Stufe. Lauf j ist damit für alle Verteilungen dieselbe Schicht. OCBA, KG und "
                "Top-Two rechnen die Verteilungen weiter als unabhängig, also **außerhalb ihrer Voraussetzung**; Verfahren für korrelierte Läufe sind hier nicht gebaut.")
st.markdown(f"**Eine Auswahl aus dem Vorrat, live** mit dem Verfahren aus der Seitenleiste ({C.VERFAHREN_NAMEN[settings.verfahren]}, n0 = 5, wo es eines hat)")
with st.spinner("Auswahl aus dem Vorrat …"):
    l5 = _lauf(ev.Settings(lage="lkw_crn" if e5_modus == "gemeinsam" else "lkw", je=e5_je, verfahren=settings.verfahren, n0=5, seed=settings.seed))
h1, h2, h3 = st.columns(3)
h1.metric("Gewählt", l5.namen[l5.wahl], delta="die beste" if l5.wahl == l5.beste else "nicht die beste", delta_color="off")
h2.metric("Opportunitätskosten dieser Auswahl", zahl(l5.abstand), delta=f"beste: {l5.namen[l5.beste]}", delta_color="off")
h3.metric("Läufe der gewählten", ganz(l5.ergebnis.n[0, l5.wahl]), delta=f"von {ganz(l5.ergebnis.n[0].sum())}", delta_color="off")

z5 = P.veh(e5_je, e5_modus)
meth5 = tab["zellen"][z5]["methoden"]
gruppe5 = ev.gruppe(tab, z5, e5_einstellung)
extra5 = [s for s in ("kg/eingesetzt/5", "toptwo/normal/5", "halving/alle/0") if e5_einstellung == "standard"]
st.markdown(f"**Vorgerechnet** ({ganz(tab['zellen'][z5]['M'])} Auswahlen je Zeile, aus dem Vorrat)")
_tabelle(pd.DataFrame([{
    "Verfahren": ev.anzeige_name(s, z5) + (" (weitere Fassung, nicht im Satz unten)" if s in extra5 else ""),
    "EOC": f"{zahl(meth5[s]['eoc'], 3)} ± {zahl(meth5[s]['se_eoc'], 3)}",
    "gegen gleich verteilt (gepaart)": "-" if s == P.GLEICH else f"{vorzeichen(meth5[s]['d_eoc'], 3)} ± {zahl(meth5[s]['se_d_eoc'], 3)}",
    "PGS(2)": anteil(meth5[s]["pgs"]), "PCS": anteil(meth5[s]["pcs"]),
} for s in gruppe5 + extra5]))
st.plotly_chart(build_e5([(ev.anzeige_name(s, z5).replace(" [Annahme gleicher Streuungen, hier falsch]", " (gepoolt, Annahme falsch)"),
                           meth5[s]["eoc"], meth5[s]["se_eoc"], s) for s in gruppe5]), width="stretch", key="e5_chart")
st.caption("Fehlerbalken: 2 Standardfehler. „Abgestimmt“ wählt je Verfahren die Fassung mit den kleinsten EOC auf einem getrennten Zufalls-Seed.")
oben5, schlecht5, offen5 = ev.e5_auswertung(tab, z5, e5_einstellung)
_verdikt(ev.verdict_e5(e5_je, e5_einstellung, oben5, schlecht5, offen5))
i1, i2 = st.columns([3, 2])
i1.plotly_chart(build_korrelation(_korrelation(e5_modus), W.namen()), width="stretch", key="e5_korr")
kor = tab["vorrat"][e5_modus]
i2.markdown(f"**Korrelation der Kosten zwischen den Verteilungen** im Vorrat: Median {zahl(kor['median'], 3)}, "
            f"von {zahl(kor['min'], 3)} bis {zahl(kor['max'], 4)}.")
i2.caption(_pool_satz(e5_modus))
fr = tab["frisch"].get(P.veh(30, e5_modus))
if fr:
    st.markdown(f"**Gegenprobe mit frisch simulierten Schichten** (30 je Verteilung, {ganz(fr['M'])} Auswahlen, nichts verschoben) neben dem Vorrat:")
    pool30 = tab["zellen"][P.veh(30, e5_modus)]["methoden"]
    _tabelle(pd.DataFrame([{
        "Verfahren": P.name(s), "EOC frisch": f"{zahl(fr['methoden'][s]['eoc'], 3)} ± {zahl(fr['methoden'][s]['se_eoc'], 3)}",
        "EOC Vorrat": f"{zahl(pool30[s]['eoc'], 3)} ± {zahl(pool30[s]['se_eoc'], 3)}",
        "Abstand in Standardfehlern": zahl((fr["methoden"][s]["eoc"] - pool30[s]["eoc"]) /
                                           max(np.hypot(fr["methoden"][s]["se_eoc"], pool30[s]["se_eoc"]), 1e-12), 1),
        "frisch gegen gleich verteilt (gepaart)": "-" if s == P.GLEICH else
        f"{vorzeichen(fr['methoden'][s]['d_eoc'], 4)} ± {zahl(fr['methoden'][s]['se_d_eoc'], 4)}",
    } for s in (P.GLEICH, *P.VOREINSTELLUNGEN)]))
    gruppen_f = ev.frisch_gegen_gleich(tab, P.veh(30, e5_modus))
    _verdikt(ev.verdict_frisch(*([P.name(s, kurz=True) for s in gruppen_f[art]] for art in ("besser", "schlechter", "offen"))))

st.markdown("---")

# --- Grenzen ----------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    f"""
| Annahme | Was hier gilt und was nicht | Wer setzt an |
|---|---|---|
| **Festes Budget** | Keines der Verfahren sagt für diese Aufgaben eine Trefferquote zu. Wer eine Zusage braucht (feste Sicherheit), ist hier nicht abgedeckt. | [auswahlzusage-demo]({GITHUB}auswahlzusage-demo) |
| **Gemessene Aufgaben** | Alle Zahlen gelten für diese Aufgaben, Fassungen, Budgets und Wiederholungszahlen. Eine feste Rangfolge ergibt sich daraus nicht. | - |
| **Normale Läufe** | Außer in sechs schiefen Aufgaben der Übersicht und an der Lkw-Abfertigung sind die Läufe normal. | - |
| **Unabhängige Läufe** | Mit gemeinsamen Zufallszahlen (Experiment 5) rechnen OCBA, Knowledge Gradient und Top-Two außerhalb ihrer Voraussetzung; gemessen an nur einem Beispiel. | [auswahl-zufallszahlen-demo]({GITHUB}auswahl-zufallszahlen-demo) |
| **Endlich viele Varianten ohne Nähe** | Höchstens 100 Varianten, keine Ähnlichkeit zwischen ihnen. Für stetige Einstellungen mit Ersatzmodell: [noisy-bo-demo]({GITHUB}noisy-bo-demo) (dort werden Wiederholungen gleich verteilt). | [viele-varianten-demo]({GITHUB}viele-varianten-demo) |
| **Nur die Wahl am Ende zählt** | Was die Läufe während des Verteilens einbringen, zählt nicht. Geht es um den Ertrag unterwegs, ist das ein Bandit-Problem: [bandit-demo]({GITHUB}bandit-demo). Was ein Test nach einer ergebnisabhängigen Zuteilung noch wert ist, misst [bandit-vs-ab-demo]({GITHUB}bandit-vs-ab-demo) für eine Bandit-Zuteilung; hier wird nicht getestet. | - |
| **Feste Einstellungen** | β = ½ bei Top-Two ist nicht abgestimmt; eine Mindestzahl je Variante während des Verteilens ist nicht eingebaut; OCBA verteilt Lauf für Lauf (Schrittweite 1). Die gleich verteilte Wahl aus Szenarien zeigt [stichprobenbaum-demo]({GITHUB}stichprobenbaum-demo). | - |
"""
)

st.markdown("---")

# --- Vergleich --------------------------------------------------------------------------------------------------------------------------------------
with st.expander("🔧 Alle Aufgaben im Vergleich"):
    st.markdown("**Zählung über die 45 Aufgaben, feste Fassungen** (n0 = 5, wo es eines gibt). Vorn bzw. hinten: gepaart mehr als 2 Standardfehler, synthetisch "
                "zusätzlich mindestens 0,005 in der Trefferquote; an der Lkw-Abfertigung nach EOC. „Offen“ ist alles Übrige: höchstens 2 Standardfehler oder "
                "kleiner als 0,005 (die vierte Spalte nennt die offenen mit mehr als 2 Standardfehlern). Die letzten Spalten zählen **ohne** die Schwelle 0,005.")
    zeilen = []
    for s in P.STANDARD8[1:]:
        mit, ohne = ev.zaehle(tab, s), ev.zaehle(tab, s, schwelle=0.0)
        zeilen.append({"Fassung": P.name(s), "vorn": len(mit["vorn"]), "hinten": len(mit["hinten"]), "offen": len(mit["offen"]),
                       "offen mit mehr als 2 SE": len(mit["knapp_vorn"]) + len(mit["knapp_hinten"]),
                       "vorn (ohne 0,005)": len(ohne["vorn"]), "hinten (ohne 0,005)": len(ohne["hinten"])})
    _tabelle(pd.DataFrame(zeilen))
    st.markdown("**Je Aufgabe:** Trefferquote (PCS); an der Lkw-Abfertigung die EOC.")
    voll = []
    for z in P.AUFGABEN:
        lkw = P.zerlege(z)["art"] == "veh"
        e = tab["zellen"][z]["methoden"]
        voll.append({"Aufgabe": ev.zellen_name(z), "Auswahlen": ganz(tab["zellen"][z]["M"]),
                     **{P.name(s, mit_n0=False, kurz=True): zahl(e[s]["eoc" if lkw else "pcs"], 3) for s in P.STANDARD8}})
    _tabelle(pd.DataFrame(voll))
    st.markdown("**Abgestimmte Fassungen** (zwölf Zellen aus den Experimenten 4 und 5; die Fassung wurde auf einem getrennten Zufalls-Seed gewählt):")
    _tabelle(pd.DataFrame([{
        "Aufgabe": ev.zellen_name(z),
        **{P.KURZ_REGEL[f]: f"{P.name(tab['abgestimmt'][z][f]).split('(', 1)[1][:-1]}: "
                            f"{zahl(tab['zellen'][z]['methoden'][tab['abgestimmt'][z][f]]['eoc' if z.startswith('veh') else 'pcs'], 3)}"
           for f in P.FAMILIEN},
    } for z in P.ABSTIMM_ZELLEN]))

# --- Mathematik -------------------------------------------------------------------------------------------------------------------------------------
with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/wer-bekommt-die-naechsten-laeufe-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $k$ Varianten, deren Läufe $Y_{ij}$ verrauscht sind, und ein Budget von $T$ Läufen. Gesucht ist eine Verteilregel, die am Ende möglichst oft die beste Variante $b$ wählt oder den Abstand der gewählten zur besten klein hält.

| Symbol | Bedeutung |
|---|---|
| $k$, $T$ | Zahl der Varianten; Zahl der Läufe insgesamt |
| $Y_{ij}$ | Ergebnis des Laufs $j$ der Variante $i$ |
| $\mu_i$, $\sigma_i$ | wahres Mittel und wahre Streuung der Variante $i$ |
| $b$, $\hat b$ | wirklich beste Variante; gewählte Variante (in den OCBA-Formeln: die mit dem größten Mittel) |
| $n_i$, $\bar y_i$, $S_i^2$ | Zahl der Läufe, Mittel und Stichprobenvarianz der Variante $i$ |
| $n_0$ | Läufe je Variante im Anlauf |
| $d_i$ | Abstand der Variante $i$ zur Führenden |
| $\delta$ | Abstand, den man noch als gut genug ansieht |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/wer-bekommt-die-naechsten-laeufe-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Problem.** $k$ Varianten; Lauf $j$ der Variante $i$ liefert $Y_{ij}$ mit Mittel $\mu_i$ und Streuung $\sigma_i$. Größer ist besser (an der Lkw-Abfertigung
$Y$ = minus Kosten). Es gibt $T$ Läufe. Gewählt wird eine Variante $\hat b$; $b$ ist die wirklich beste. $n_i$ ist die Zahl der Läufe von $i$,
$\bar y_i$ ihr Mittel, $S_i^2$ ihre Stichprobenvarianz (Teiler $n_i - 1$).

$$\text{PCS} = P(\hat b = b), \qquad \text{PGS}(\delta) = P(\mu_b - \mu_{\hat b} < \delta), \qquad \text{EOC} = E[\mu_b - \mu_{\hat b}]$$

**OCBA** (Anteile nach Hong, Fan und Luo, Verfahren 4; die Prozedur dort verlangt $n_0 \ge 5$, die Messungen mit kürzerem Anlauf liegen außerhalb
dieser Vorgabe). $\hat b$ ist hier die Variante mit dem größten Mittel, $d_i = \bar y_{\hat b} - \bar y_i$:

$$n_i \propto \frac{S_i^2}{d_i^2} \;\; (i \neq \hat b), \qquad n_{\hat b} = S_{\hat b} \sqrt{\sum_{i \neq \hat b} \frac{n_i^2}{S_i^2}}$$

Je Schritt wird das Soll für „bisher + 1“ Läufe gebildet; der Lauf geht an die Variante mit der größten Fehlmenge Soll − Ist. Die Formel stammt aus einer Näherung
der PCS mit **bekannten** Mitteln und Streuungen; mit Schätzwerten ist OCBA eine Heuristik.

**Gepoolte Varianz** (setzt gleiche Streuungen voraus):

$$S_p^2 = \frac{\sum_i (n_i - 1) S_i^2}{\sum_i n_i - k}$$

**Knowledge Gradient** (Frazier, Powell und Dayanik). Bei bekannter Varianz $\sigma_i^2$ ändert ein weiterer Lauf das Mittel um eine Normalzahl mit Streuung
$\tilde\sigma_i$:

$$\tilde\sigma_i^2 = \frac{\sigma_i^2}{n_i (n_i + 1)}, \qquad \zeta_i = \frac{\lvert \bar y_i - \max_{j \neq i} \bar y_j \rvert}{\tilde\sigma_i}$$

Gemessen wird die Variante mit dem größten Wert $\tilde\sigma_i\, f(-\zeta_i)$ mit $f(z) = z\,\Phi(z) + \varphi(z)$. Bei unbekannter Varianz (Student-Fassung,
$\nu = n_i - 1$, $\tilde\sigma_i^2 = S_i^2 / (n_i (n_i+1))$) steht statt $f(-\zeta)$:

$$\Psi_\nu(\zeta) = \frac{\nu + \zeta^2}{\nu - 1}\, \varphi_\nu(\zeta) - \zeta\, \Phi_\nu(-\zeta)$$

$\varphi_\nu$ und $\Phi_\nu$ sind Dichte und Verteilungsfunktion der Student-Verteilung. Die Sätze der Originalarbeit gelten nur für bekannte Varianz.

**Top-Two** (nach Russo). $\alpha_i$ sei die Wahrscheinlichkeit, dass eine Ziehung aus den Posterioren Variante $i$ vorn sieht, und $\beta = \tfrac12$. Beim
Neuziehen ohne Grenze bekommt $i$ den nächsten Lauf mit der Wahrscheinlichkeit

$$\psi_i = \alpha_i \Big( \beta + (1 - \beta) \sum_{j \neq i} \frac{\alpha_j}{1 - \alpha_j} \Big)$$

Die t-Posterior ist $\bar y_i + \tfrac{S_i}{\sqrt{n_i}}\, t_{n_i - 1}$. Nach 16 erfolglosen Neuziehungen wird der Herausforderer $J \neq I$ hier mit
Wahrscheinlichkeit proportional zu $P(\theta_J > \theta_I)$ gezogen (bei t-Posterioren zusätzlich nach Welch genähert).

**Sequential Halving** (Karnin, Koren und Somekh). In Runde $r = 1, \dots, \lceil \log_2 k \rceil$ bekommt jede der $\lvert S_r \rvert$ verbliebenen Varianten
$t_r$ neue Läufe, in der letzten Runde den Rest; danach bleibt die bessere Hälfte:

$$t_r = \left\lfloor \frac{T}{\lvert S_r \rvert \, \lceil \log_2 k \rceil} \right\rfloor$$

Die Fehlerschranke der Arbeit setzt Werte in $[0, 1]$ voraus.

**Exakte PCS der Gleichverteilung** mit $n$ Läufen je Variante bei normalen Läufen:

$$\text{PCS} = \int_{-\infty}^{\infty} \varphi(z) \prod_{i \neq b} \Phi\!\left( \frac{\mu_b + \sigma_b z / \sqrt n - \mu_i}{\sigma_i / \sqrt n} \right) dz$$

**Literatur.** Die Regeln folgen Hong, Fan und Luo (Übersicht, arXiv 2008.00249), Frazier, Powell und Dayanik (SIAM J. Control Optim. 47, 2008), Russo
(arXiv 1602.08448) und Karnin, Koren und Somekh (ICML 2013); Wu und Zhou (arXiv 1811.12183) zum festen Anlauf. Die Übersicht von Hong, Fan und Luo ist für die
OCBA-Prozedur gelesen, die übrigen vier Arbeiten sind in Teilen eingesehen. Die Originalarbeit zu OCBA (Chen u. a. 2000) wurde nicht gelesen.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
