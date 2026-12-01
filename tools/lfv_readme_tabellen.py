"""Gibt die Zahlentabellen der README aus den eingefrorenen Daten aus (Markdown). Dieselben Funktionen prüft tests/test_claims.py gegen die README.

    python tools/lfv_readme_tabellen.py"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import lfv_evaluation as ev  # noqa: E402
import lfv_zellen as P  # noqa: E402
from lfv_format import zahl  # noqa: E402


def _z(tab, zelle):
    return tab["zellen"][zelle]["methoden"]


def zaehlung(tab):
    zeilen = ["| Feste Fassung | vorn | dahinter | offen | davon mehr als 2 SE, unter 0,005 (davor / dahinter) | vorn / dahinter ohne die Schwelle 0,005 |",
              "|---|---|---|---|---|---|"]
    for s in P.STANDARD8[1:]:
        a, b = ev.zaehle(tab, s), ev.zaehle(tab, s, schwelle=0.0)
        zeilen.append(f"| {P.name(s)} | {len(a['vorn'])} | {len(a['hinten'])} | {len(a['offen'])} | {len(a['knapp_vorn'])} / {len(a['knapp_hinten'])} "
                      f"| {len(b['vorn'])} / {len(b['hinten'])} |")
    return zeilen


def anlauf_kurve(tab, lage="unguenstig"):
    zeilen = ["| n0 | 2 | 3 | 5 | 10 | 20 |", "|---|---|---|---|---|---|"]
    for fassung, titel in (("ocba/eigen", "OCBA, eigene Varianz"), ("ocba/gepoolt", "OCBA, gepoolte Varianz"), ("kg/student", "KG, Student"),
                           ("kg/eingesetzt", "KG, eingesetzte Varianz"), ("toptwo/t", "Top-Two, t-Posterior"), ("halving/alle", "Sequential Halving, Vorlauf n0, alle Läufe")):
        werte = []
        for n0 in P.N0_RASTER:
            e = _z(tab, P.syn(10, 30, lage)).get(f"{fassung}/{n0}")
            werte.append("nicht definiert" if e is None else zahl(e["pcs"], 3))
        zeilen.append(f"| {titel} | " + " | ".join(werte) + " |")
    return zeilen


def budget(tab, lage):
    zeilen = ["| Läufe je Variante | 10 | 20 | 30 | 50 | 100 |", "|---|---|---|---|---|---|"]
    for s in P.BUDGET_VERFAHREN:
        zeilen.append(f"| {P.name(s)} | " + " | ".join(zahl(_z(tab, P.syn(10, tk, lage))[s]["pcs"], 3) for tk in P.BUDGET_RASTER) + " |")
    return zeilen


ANLAUF_ZEILEN = ("ocba/eigen", "ocba/gepoolt", "kg/eingesetzt", "kg/student", "toptwo/normal", "toptwo/t")


def anlauf32(tab):
    zeilen = ["| Fassung | n0 = 2 | n0 = 3 | n0 = 5 |", "|---|---|---|---|"]
    for f in ANLAUF_ZEILEN:
        werte = []
        for n0 in (2, 3, 5):
            z = ev.zaehle(tab, f"{f}/{n0}", P.FEST32)
            if z["fehlt"]:
                werte.append("nicht definiert" if (f == "kg/student" and n0 == 2) else "nicht gemessen")
            else:
                werte.append(str(len(z["hinten"])))
        zeilen.append(f"| {P.name(f + '/2', mit_n0=False)} | " + " | ".join(werte) + " |")
    return zeilen


def strukturen(tab):
    zeilen = ["| Aufgabe (30 je Variante) | gleich verteilt | OCBA | KG | Top-Two | Sequential Halving |", "|---|---|---|---|---|---|"]
    for k in (5, 20):
        for s, titel in (("unguenstig", "gleiche Streuungen"), ("laut", "beste laut"), ("leise", "beste leise")):
            zelle = P.syn(k, 30, s)
            e = _z(tab, zelle)
            teile = []
            for f, std in zip(P.FAMILIEN, P.VOREINSTELLUNGEN):
                t = tab["abgestimmt"][zelle][f]
                stern = " *" if P.gepoolt(t) and not P.annahme_gleiche_streuung_gilt(zelle) else ""
                teile.append(f"{zahl(e[std]['pcs'], 3)} / {zahl(e[t]['pcs'], 3)}{stern}")
            zeilen.append(f"| k = {k}, {titel} | {zahl(e[P.GLEICH]['pcs'], 3)} | " + " | ".join(teile) + " |")
    return zeilen


def lkw(tab, modus):
    zeilen = ["| Läufe je Verteilung | gleich verteilt | OCBA | KG | Top-Two | Sequential Halving |", "|---|---|---|---|---|---|"]
    for tk in (10, 30, 100):
        zelle = P.veh(tk, modus)
        e = _z(tab, zelle)
        teile = []
        for f, std in zip(P.FAMILIEN, P.VOREINSTELLUNGEN):
            t = tab["abgestimmt"][zelle][f]
            marke = lambda s: {"hinten": " (schlechter)", "offen": " (offen)", "vorn": ""}[ev.zellen_kategorie(zelle, e[s])]  # noqa: E731
            stern = " *" if P.gepoolt(t) else ""
            teile.append(f"{zahl(e[std]['eoc'], 3)}{marke(std)} / {zahl(e[t]['eoc'], 3)}{marke(t)}{stern}")
        zeilen.append(f"| {tk} | {zahl(e[P.GLEICH]['eoc'], 3)} | " + " | ".join(teile) + " |")
    return zeilen


def abgestimmte_fassungen(tab):
    zeilen = ["| Zelle | OCBA | KG | Top-Two | Sequential Halving |", "|---|---|---|---|---|"]
    for zelle in P.ABSTIMM_ZELLEN:
        teile = [P.name(tab["abgestimmt"][zelle][f]).split("(", 1)[1][:-1] for f in P.FAMILIEN]
        zeilen.append(f"| {ev.zellen_name(zelle)} | " + " | ".join(teile) + " |")
    return zeilen


def frisch(tab):
    zeilen = ["| Verfahren | unabhängig: frisch / Vorrat | gemeinsam: frisch / Vorrat |", "|---|---|---|"]
    for s in (P.GLEICH, *P.VOREINSTELLUNGEN):
        teile = []
        for modus in ("unabhaengig", "gemeinsam"):
            zelle = P.veh(30, modus)
            f, v = tab["frisch"][zelle]["methoden"][s], _z(tab, zelle)[s]
            teile.append(f"{zahl(f['eoc'], 3)} ± {zahl(f['se_eoc'], 3)} / {zahl(v['eoc'], 3)} ± {zahl(v['se_eoc'], 3)}")
        zeilen.append(f"| {P.name(s)} | " + " | ".join(teile) + " |")
    return zeilen


def zweit(tab):
    zeilen = ["| Feste Fassung | erster Mess-Seed: vorn / dahinter / offen | zweiter Mess-Seed: vorn / dahinter / offen |", "|---|---|---|"]
    aufgaben = P.zweit_aufgaben()
    tab2 = {"zellen": tab["zweit"]}
    for s in P.ZWEIT_VERFAHREN[1:]:
        a, b = ev.zaehle(tab, s, aufgaben), ev.zaehle(tab2, s, aufgaben)
        zeilen.append(f"| {P.name(s)} | " + " / ".join(str(len(a[x])) for x in ("vorn", "hinten", "offen")) + " | "
                      + " / ".join(str(len(b[x])) for x in ("vorn", "hinten", "offen")) + " |")
    return zeilen


if __name__ == "__main__":
    tab = ev.tabellen()
    for titel, zeilen in (("zaehlung", zaehlung(tab)), ("anlauf_kurve", anlauf_kurve(tab)), ("anlauf_gestreut", anlauf_kurve(tab, "gestreut")),
                          ("budget unguenstig", budget(tab, "unguenstig")), ("budget gestreut", budget(tab, "gestreut")), ("anlauf32", anlauf32(tab)),
                          ("strukturen", strukturen(tab)), ("lkw unabhaengig", lkw(tab, "unabhaengig")), ("lkw gemeinsam", lkw(tab, "gemeinsam")),
                          ("frisch", frisch(tab)), ("abgestimmt", abgestimmte_fassungen(tab)), ("zweit", zweit(tab) if "zweit" in tab else [])):
        print(f"\n## {titel}\n")
        print("\n".join(zeilen))
