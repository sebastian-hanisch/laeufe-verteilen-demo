"""Plotly-Abbildungen (alle Achsen gesperrt, damit Wischen auf dem Telefon die Seite bewegt)."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import lfv_constants as C
import lfv_zellen as P
from lfv_format import zahl


def _fest(fig, hoehe: int, legende: bool = True):
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=30, b=10), showlegend=legende,
                      legend=dict(orientation="h", yanchor="top", y=-0.22, x=0))
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _farbe(schluessel: str) -> str:
    return C.FARBEN[schluessel.split("/")[0]]


def build_stand(namen, n, mittel, wahr, beste: int, naechste, gewaehlt=None):
    """Oben die Läufe je Variante, unten Zwischenmittel und wahrer Wert (an der Lkw-Abfertigung in Kosten)."""
    farben = [C.FARBE_BESTE if i == beste else C.FARBE_ANDERE for i in range(len(namen))]
    if naechste is not None:
        farben[naechste] = C.FARBE_NAECHSTE
    if gewaehlt is not None:
        farben[gewaehlt] = C.FARBE_NAECHSTE
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, row_heights=[0.55, 0.45],
                        subplot_titles=("Läufe je Variante", "Zwischenmittel (Punkt) und wahrer Wert (Strich)"))
    fig.add_trace(go.Bar(x=namen, y=[int(v) for v in n], marker_color=farben, name="Läufe", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=namen, y=[None if v != v else round(float(v), 4) for v in mittel], mode="markers", marker=dict(size=9, color=farben),
                             name="Zwischenmittel", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=namen, y=[round(float(v), 4) for v in wahr], mode="markers",
                             marker=dict(symbol="line-ew-open", size=18, color="rgba(90,90,90,0.9)", line=dict(width=2)), name="wahr", showlegend=False), row=2, col=1)
    return _fest(fig, 430, legende=False)


def build_e1_laeufe(laeufe_x, laeufe_g, name: str):
    raenge = [f"{i + 1}." for i in range(len(laeufe_x))]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=raenge, y=np.round(laeufe_x, 2).tolist(), name=name, marker_color="#4c78a8"))
    fig.add_trace(go.Bar(x=raenge, y=np.round(laeufe_g, 2).tolist(), name="gleich verteilt", marker_color=C.FARBEN["gleich"]))
    fig.update_layout(barmode="group", xaxis_title="wahrer Rang der Variante (1. = beste)", yaxis_title="Läufe im Mittel")
    return _fest(fig, 320)


def build_e2(reihen: dict, gleich: float, markiert: str, n0: int):
    """reihen: Fassung -> [(n0, PCS)]."""
    fig = go.Figure()
    for fassung, punkte in reihen.items():
        dick = fassung == markiert
        fig.add_trace(go.Scatter(x=[str(p[0]) for p in punkte], y=[round(p[1], 4) for p in punkte], mode="lines+markers", name=C.E2_FASSUNG_NAMEN[fassung],
                                 line=dict(width=4 if dick else 1.5, color=_farbe(fassung), dash="dot" if fassung.endswith(("gepoolt", "eingesetzt")) else "solid"),
                                 opacity=1.0 if dick else 0.55))
    fig.add_trace(go.Scatter(x=[str(x) for x in C.N0_WERTE], y=[round(gleich, 4)] * len(C.N0_WERTE), mode="lines", name="gleich verteilt",
                             line=dict(width=3, color=C.FARBEN["gleich"], dash="dash")))
    fig.update_layout(xaxis_title="n0: Läufe je Variante im Anlauf (k = 10, 30 Läufe je Variante)", yaxis_title="Trefferquote (PCS)")
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=[str(x) for x in C.N0_WERTE])
    if str(n0) in [str(x) for x in C.N0_WERTE]:
        fig.add_vline(x=list(map(str, C.N0_WERTE)).index(str(n0)), line_width=1, line_dash="dot", line_color="rgba(120,120,120,0.8)")
    return _fest(fig, 420)


def build_e3(reihen: dict, je: int, markiert: str):
    """reihen: Verfahrensschlüssel -> [(je Variante, PCS)]."""
    fig = go.Figure()
    for schluessel, punkte in reihen.items():
        dick = schluessel == markiert
        fig.add_trace(go.Scatter(x=[str(p[0]) for p in punkte], y=[round(p[1], 4) for p in punkte], mode="lines+markers",
                                 name=P.name(schluessel, kurz=True),
                                 line=dict(width=4 if dick else 1.8, color=_farbe(schluessel), dash="dash" if schluessel == P.GLEICH else
                                           ("dot" if schluessel.endswith("/2") else "solid")), opacity=1.0 if dick or schluessel == P.GLEICH else 0.7))
    fig.update_layout(xaxis_title="Läufe je Variante (k = 10)", yaxis_title="Trefferquote (PCS)")
    stufen = [str(t) for t in P.BUDGET_RASTER]
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=stufen)
    fig.add_vline(x=stufen.index(str(je)), line_width=1, line_dash="dot", line_color="rgba(120,120,120,0.8)")
    return _fest(fig, 420)


def build_e4(gruppen: list, gleich: float, gepoolt_falsch: set):
    """gruppen: [(Familie, Standard-Schlüssel, PCS Standard, abgestimmter Schlüssel, PCS abgestimmt)]; gepoolte Balken mit falscher Annahme schraffiert."""
    namen = [P.KURZ_REGEL[g[0]] for g in gruppen]
    fig = go.Figure()
    for stelle, titel, farbe in ((1, "Standard", "#9ecae1"), (3, "abgestimmt", "#3182bd")):
        schluessel = [g[stelle] for g in gruppen]
        werte = [round(g[stelle + 1], 4) for g in gruppen]
        muster = ["/" if s in gepoolt_falsch else "" for s in schluessel]
        fig.add_trace(go.Bar(x=namen, y=werte, name=titel, marker=dict(color=farbe, pattern=dict(shape=muster)), text=[zahl(w, 3) for w in werte],
                             textposition="outside", customdata=[P.name(s, kurz=True) for s in schluessel], hovertemplate="%{customdata}: %{y}<extra></extra>"))
    fig.add_hline(y=gleich, line_dash="dash", line_color=C.FARBEN["gleich"], annotation_text=f"gleich verteilt {zahl(gleich, 3)}", annotation_position="bottom right")
    fig.update_layout(barmode="group", yaxis_title="Trefferquote (PCS)", yaxis_range=[0, 1.12])
    return _fest(fig, 400)


def build_e5(zeilen: list):
    """zeilen: [(Name, EOC, Standardfehler, Verfahrensschlüssel)]."""
    fig = go.Figure(go.Bar(x=[z[0] for z in zeilen], y=[round(z[1], 4) for z in zeilen], error_y=dict(type="data", array=[round(2 * z[2], 4) for z in zeilen]),
                           marker_color=[_farbe(z[3]) for z in zeilen]))
    fig.update_layout(yaxis_title="erwartete Opportunitätskosten (kleiner ist besser)")
    return _fest(fig, 360, legende=False)


def build_korrelation(matrix, namen):
    fig = go.Figure(go.Heatmap(z=np.round(matrix, 3).tolist(), x=namen, y=namen, zmin=-1, zmax=1, colorscale="RdBu", reversescale=True,
                               colorbar=dict(title=dict(text="r", side="top"), tickvals=[-1, 0, 1])))
    fig.update_yaxes(autorange="reversed")
    return _fest(fig, 430, legende=False)
