"""Misst die eingefrorenen Tabellen `data/lfv_tabellen.json` (SplitMix64, Verfahren dieses Repos).

    python tools/lfv_make_tables.py --sekunden 400    # offene Zellen rechnen, höchstens so lange (mehrfach aufrufen, bis „0 offen“)
    python tools/lfv_make_tables.py --frisch 0        # frisch simulierte Gegenprobe, Teil 0 bis 3 (je ein Aufruf)
    python tools/lfv_make_tables.py --zweitseed 400   # Zählung mit zweitem Mess-Seed (ohne k = 100), mehrfach bis „0 offen“
    python tools/lfv_make_tables.py --frisch-zusatz   # zweite frische Rechnung für gleich verteilt mit gemeinsamen Zufallszahlen
    python tools/lfv_make_tables.py --rueckfall       # Gegenprobe zur Näherung bei Top-Two (16 gegen 511 Neuziehungen)
    python tools/lfv_make_tables.py --zusammen        # Teilergebnisse zur JSON-Datei zusammensetzen
    python tools/lfv_make_tables.py --check           # Form, Prüfsumme, Vorrat-Summe und eine neu gerechnete Teilmenge

Teilergebnisse liegen in `data/teile/` (nicht im Repo)."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import lfv_core as K  # noqa: E402
import lfv_frisch as F  # noqa: E402
import lfv_messung as MS  # noqa: E402
import lfv_zellen as P  # noqa: E402
import lfv_regeln as G  # noqa: E402
import lfv_vorrat as W  # noqa: E402

TEILE = ROOT / "data" / "teile"
ZIEL = ROOT / "data" / "lfv_tabellen.json"
FRISCH_ZELLEN = (P.veh(30, "unabhaengig"), P.veh(30, "gemeinsam"))
FRISCH_VERFAHREN = (P.GLEICH,) + P.VOREINSTELLUNGEN
FRISCH_M, FRISCH_TEIL = 2000, 1000
FRISCH_ZUSATZ_M, FRISCH_ZUSATZ_SEED = 4000, 777
RUECKFALL_ZELLEN = ((P.syn(10, 30, "unguenstig"), 4000), (P.syn(20, 100, "unguenstig"), 1000))      # (Zelle, Wiederholungen)
CHECK = ((P.syn(5, 10, "unguenstig"), "ocba/eigen/5"), (P.syn(5, 10, "unguenstig"), "kg/student/5"), (P.syn(5, 10, "unguenstig"), "toptwo/t/5"),
         (P.syn(20, 30, "laut"), "halving/runde/0"), (P.veh(10, "gemeinsam"), "ocba/eigen/5"), (P.veh(10, "unabhaengig"), "gleich/-/0"))

_vorrat = None


def vorrat():
    global _vorrat
    if _vorrat is None:
        _vorrat = W.lade()
    return _vorrat


def datei(art: str, zelle: str, schluessel: str) -> Path:
    return TEILE / art / f"{zelle}__{schluessel.replace('/', '+')}.npz"


def speichere(pfad: Path, m: MS.Messung, sekunden: float):
    pfad.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pfad, richtig=np.packbits(m.richtig), gut=np.packbits(m.gut), verlust=m.verlust.astype(np.float32), M=m.richtig.size,
                        rueckfall=m.rueckfall, gesucht=m.gesucht, sekunden=sekunden)


def lade_teil(art: str, zelle: str, schluessel: str) -> MS.Messung:
    with np.load(datei(art, zelle, schluessel)) as d:
        M = int(d["M"])
        return MS.Messung(np.unpackbits(d["richtig"])[:M].astype(bool), np.unpackbits(d["gut"])[:M].astype(bool), d["verlust"].astype(np.float64),
                          int(d["rueckfall"]), int(d["gesucht"]))


def aufwand(job) -> float:
    art, zelle, v = job
    z = P.zerlege(zelle)
    faktor = {"gleich": 0.05, "halving": 0.1, "ocba": 1.0, "kg": 2.0, "toptwo": 3.0}[v.split("/")[0]]
    M = P.abstimm_wiederholungen(zelle) if art == "stimm" else P.wiederholungen(zelle)
    return faktor * z["k"] * z["tk"] * (M + 2000) * (1 + z["k"] / 30)


def waehle_abgestimmt(zelle: str, familie: str) -> str:
    """Die beste Fassung auf dem Abstimm-Seed: synthetisch größte PCS (dann kleinster Verlust), an der Lkw-Abfertigung kleinste Opportunitätskosten."""
    werte = []
    for v in P.gitter(zelle, familie):
        if not P.zulaessig(v, zelle):
            continue
        m = lade_teil("stimm", zelle, v)
        pcs, eoc = float(m.richtig.mean()), float(m.verlust.mean())
        werte.append(((-eoc, pcs) if P.zerlege(zelle)["art"] == "veh" else (pcs, -eoc), v))
    return max(werte)[1]


def abgestimmte() -> dict:
    return {z: {f: waehle_abgestimmt(z, f) for f in P.FAMILIEN} for z in P.ABSTIMM_ZELLEN}


def rand_wahl() -> dict:
    """Das n0 mit der größten PCS auf dem Abstimm-Seed; bei Gleichstand das kleinste (am wenigsten Anlauf)."""
    aus = {}
    for z in P.RAND_ZELLEN:
        werte = [(float(lade_teil("stimm", z, f"ocba/eigen/{n}").richtig.mean()), -n) for n in P.RAND_N0 if P.zulaessig(f"ocba/eigen/{n}", z)]
        aus[z] = -max(werte)[1]
    return aus


def jobs_mess() -> list:
    return [("mess", z, v) for z, liste in P.messzellen().items() for v in liste]


def jobs_stimm() -> list:
    return [("stimm", z, v) for z, v in P.abstimmjobs()]


def jobs_nachmessen() -> list:
    plan = P.messzellen()
    aus = []
    for z, wahl in abgestimmte().items():
        aus += [("mess", z, v) for v in wahl.values() if v not in plan.get(z, [])]
    for z, n in rand_wahl().items():
        v = f"ocba/eigen/{n}"
        if v not in plan.get(z, []):
            aus.append(("mess", z, v))
    return aus


def jobs_zweit() -> list:
    return [("zweit", z, v) for z in P.zweit_aufgaben() for v in P.ZWEIT_VERFAHREN]


def zweitseed(sekunden: float):
    t0 = time.time()
    offen = sorted((j for j in jobs_zweit() if not datei(*j).exists()), key=lambda j: aufwand(("mess", j[1], j[2])))
    print(f"{len(offen)} Zellen der Gegenprobe offen", flush=True)
    fertig = 0
    for art, zelle, v in offen:
        if time.time() - t0 > sekunden:
            break
        t1 = time.time()
        m = MS.rechne(zelle, v, P.wiederholungen(zelle), P.SEED_ZWEIT, vorrat() if zelle.startswith("veh") else None)
        speichere(datei(art, zelle, v), m, time.time() - t1)
        fertig += 1
    print(f"{fertig} gerechnet, {len(offen) - fertig} offen, {time.time() - t0:.0f} s", flush=True)


def rechne_offene(sekunden: float):
    t0 = time.time()
    jobs = jobs_stimm() + jobs_mess()
    if all(datei(*j).exists() for j in jobs_stimm()):
        jobs += jobs_nachmessen()
    offen = sorted((j for j in jobs if not datei(*j).exists()), key=aufwand)
    print(f"{len(offen)} Zellen offen", flush=True)
    fertig, laengste = 0, 0.0
    for art, zelle, v in offen:
        if time.time() - t0 > sekunden:
            break
        M = P.abstimm_wiederholungen(zelle) if art == "stimm" else P.wiederholungen(zelle)
        seed = P.SEED_STIMM if art == "stimm" else P.SEED_MESS
        t1 = time.time()
        m = MS.rechne(zelle, v, M, seed, vorrat() if zelle.startswith("veh") else None)
        speichere(datei(art, zelle, v), m, time.time() - t1)
        fertig += 1
        laengste = max(laengste, time.time() - t1)
    print(f"{fertig} gerechnet, {len(offen) - fertig} offen, längste Zelle {laengste:.0f} s, {time.time() - t0:.0f} s", flush=True)
    if not (len(offen) - fertig) and all(datei(*j).exists() for j in jobs_stimm()):
        rest = [j for j in jobs_nachmessen() if not datei(*j).exists()]
        print(f"noch {len(rest)} Nachmessungen der abgestimmten Fassungen offen (erneut aufrufen)" if rest else "alles gerechnet: 0 offen", flush=True)


def frisch(teil: int):
    """Teil 0, 1: unabhängig (Wiederholungen 0-999 bzw. 1000-1999); Teil 2, 3: gemeinsam."""
    zelle = FRISCH_ZELLEN[teil // 2]
    modus = P.zerlege(zelle)["modus"]
    wdh0 = (teil % 2) * FRISCH_TEIL
    q = F.FrischQuelle(P.SEED_MESS, modus, FRISCH_TEIL, wdh0=wdh0)
    wahr = vorrat().wahrheit_ertrag()
    T = 15 * P.zerlege(zelle)["tk"]
    pfad = TEILE / "frisch"
    pfad.mkdir(parents=True, exist_ok=True)
    for v in FRISCH_VERFAHREN:
        t0 = time.time()
        erg = K.lauf(K.Verfahren.aus(v), q, FRISCH_TEIL, 15, T, seed=P.SEED_MESS, wdh0=wdh0)
        richtig, gut, verlust = K.kennzahlen(wahr[None, :], erg.wahl, P.DELTA_LKW)
        speichere(datei("frisch", f"{zelle}_teil{teil % 2}", v), MS.Messung(richtig, gut, verlust, 0, 0), time.time() - t0)
        print(f"frisch {zelle} Teil {teil % 2} {v}: EOC {verlust.mean():.4f}, {time.time() - t0:.0f} s, {q.simuliert} Schichten", flush=True)


def frisch_zusatz():
    """Zusätzliche Gegenprobe für die eine Zelle mit größerem Abstand: gleich verteilt, gemeinsam, 30 je Verteilung, anderer Zufalls-Seed, 4 000 Auswahlen."""
    wahr = vorrat().wahrheit_ertrag()
    messungen = []
    for teil in range(FRISCH_ZUSATZ_M // FRISCH_TEIL):
        q = F.FrischQuelle(FRISCH_ZUSATZ_SEED, "gemeinsam", FRISCH_TEIL, wdh0=teil * FRISCH_TEIL, block=30)
        erg = K.lauf(K.Verfahren.aus(P.GLEICH), q, FRISCH_TEIL, 15, 450, seed=FRISCH_ZUSATZ_SEED, wdh0=teil * FRISCH_TEIL)
        messungen.append(MS.Messung(*K.kennzahlen(wahr[None, :], erg.wahl, P.DELTA_LKW), 0, 0))
        print(f"frisch zusatz Teil {teil}: EOC {messungen[-1].verlust.mean():.4f}", flush=True)
    alle = MS.Messung(*(np.concatenate([getattr(m, f) for m in messungen]) for f in ("richtig", "gut", "verlust")), 0, 0)
    TEILE.mkdir(parents=True, exist_ok=True)
    aus = {"M": FRISCH_ZUSATZ_M, "seed": FRISCH_ZUSATZ_SEED, **MS.zusammenfassen(alle)}
    (TEILE / "frisch_zusatz.json").write_text(json.dumps(aus), encoding="utf-8")
    print(aus)


def lade_frisch(zelle: str, v: str) -> MS.Messung:
    teile = [lade_teil("frisch", f"{zelle}_teil{i}", v) for i in range(2)]
    return MS.Messung(*(np.concatenate([getattr(t, f) for t in teile]) for f in ("richtig", "gut", "verlust")), 0, 0)


def rueckfall():
    """Top-Two t: 16 Neuziehungen (wie in der Demo) gegen 511, auf denselben Läufen."""
    aus = {}
    alt = (G.BLOECKE, G.NEUZIEHUNGEN)
    for zelle, M in RUECKFALL_ZELLEN:
        kurz = MS.rechne(zelle, "toptwo/t/5", M, P.SEED_MESS)
        G.BLOECKE = alt[0] + (16, 32, 64, 128, 255)
        G.NEUZIEHUNGEN = sum(G.BLOECKE)
        lang = MS.rechne(zelle, "toptwo/t/5", M, P.SEED_MESS)
        G.BLOECKE, G.NEUZIEHUNGEN = alt
        d, se = K.gepaart(kurz.richtig, lang.richtig)
        aus[zelle] = {"M": M, "pcs_16": float(kurz.richtig.mean()), "pcs_511": float(lang.richtig.mean()), "d": d, "se_d": se,
                      "anteil_16": kurz.rueckfall / kurz.gesucht, "anteil_511": lang.rueckfall / lang.gesucht}
        print(zelle, aus[zelle], flush=True)
    TEILE.mkdir(parents=True, exist_ok=True)
    (TEILE / "rueckfall.json").write_text(json.dumps(aus), encoding="utf-8")


def runde(x):
    if isinstance(x, float):
        return round(x, 6)
    if isinstance(x, dict):
        return {k: runde(v) for k, v in x.items()}
    if isinstance(x, list):
        return [runde(v) for v in x]
    return x


def pruefsumme(daten: dict) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in daten.items() if k != "pruefsumme"}, sort_keys=True).encode("utf-8")).hexdigest()


def zusammen():
    fehlt = [j for j in jobs_stimm() + jobs_mess() + jobs_nachmessen() if not datei(*j).exists()]
    if fehlt:
        raise SystemExit(f"es fehlen {len(fehlt)} Zellen, z. B. {fehlt[0]}")
    wahl = abgestimmte()
    zellen_verfahren: dict = {}
    for _, z, v in jobs_mess() + jobs_nachmessen():
        zellen_verfahren.setdefault(z, []).append(v)
    zellen, paare = {}, {}
    for z, liste in zellen_verfahren.items():
        messungen = {v: lade_teil("mess", z, v) for v in liste}
        ref = messungen.get(P.GLEICH) or (lade_teil("mess", z, P.GLEICH) if datei("mess", z, P.GLEICH).exists() else None)
        zellen[z] = {"M": P.wiederholungen(z), "methoden": {v: MS.zusammenfassen(m, ref) for v, m in messungen.items()}}
        if z in wahl:
            kandidaten = sorted(set(P.VOREINSTELLUNGEN) | set(wahl[z].values()) | {P.GLEICH})
            paare[z] = {}
            for i, a in enumerate(kandidaten):
                for b in kandidaten[i + 1:]:
                    dp, sp = K.gepaart(messungen[a].richtig, messungen[b].richtig)
                    de, se = K.gepaart(messungen[a].verlust, messungen[b].verlust)
                    paare[z][f"{a}|{b}"] = {"d_pcs": dp, "se_d_pcs": sp, "d_eoc": de, "se_d_eoc": se}
    stimm = {z: {v: {"pcs": float(lade_teil("stimm", z, v).richtig.mean()), "eoc": float(lade_teil("stimm", z, v).verlust.mean())}
                 for zz, v in P.abstimmjobs() if zz == z} for z in list(P.ABSTIMM_ZELLEN) + list(P.RAND_ZELLEN)}
    frisch_aus = {}
    for z in FRISCH_ZELLEN:
        messungen = {v: lade_frisch(z, v) for v in FRISCH_VERFAHREN}
        frisch_aus[z] = {"M": FRISCH_M, "methoden": {v: MS.zusammenfassen(m, messungen[P.GLEICH]) for v, m in messungen.items()}}
    zweit = {}
    for z in P.zweit_aufgaben():
        messungen = {v: lade_teil("zweit", z, v) for v in P.ZWEIT_VERFAHREN}
        zweit[z] = {"M": P.wiederholungen(z), "methoden": {v: MS.zusammenfassen(m, messungen[P.GLEICH]) for v, m in messungen.items()}}
    v = vorrat()
    korr = {}
    for m in W.MODI:
        kor = v.korrelation(m)
        oben = kor[np.triu_indices(15, 1)]
        korr[m] = {"median": float(np.median(oben)), "min": float(oben.min()), "max": float(oben.max()),
                   "verschiebung_max": float(np.abs(v.verschiebung[m]).max()),
                   "z_max": float(np.abs(v.verschiebung[m] / v.standardfehler[m]).max())}
    with np.load(W.DATEI) as d:
        vorrat_summe = str(d["pruefsumme"])
    daten = runde({"seed_mess": P.SEED_MESS, "seed_stimm": P.SEED_STIMM, "vorrat_summe": vorrat_summe, "zellen": zellen, "abgestimmt": wahl,
                   "rand_n0": rand_wahl(), "paare": paare, "stimm": stimm, "frisch": frisch_aus, "vorrat": korr, "zweit": zweit,
                   "rueckfall": json.loads((TEILE / "rueckfall.json").read_text(encoding="utf-8")),
                   "frisch_zusatz": json.loads((TEILE / "frisch_zusatz.json").read_text(encoding="utf-8"))})
    daten["pruefsumme"] = pruefsumme(daten)
    ZIEL.write_text(json.dumps(daten, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    sek = [float(np.load(datei(*j))["sekunden"]) for j in jobs_stimm() + jobs_mess() + jobs_nachmessen()]
    print(f"geschrieben: {ZIEL} ({ZIEL.stat().st_size / 1e3:.0f} KB), {len(sek)} Zellen, Rechenzeit zusammen {sum(sek) / 60:.0f} min, längste {max(sek):.0f} s")


def pruefe() -> int:
    fehler = []
    daten = json.loads(ZIEL.read_text(encoding="utf-8"))
    for schluessel in ("zellen", "abgestimmt", "paare", "stimm", "frisch", "vorrat", "rueckfall", "rand_n0", "zweit", "frisch_zusatz"):
        if schluessel not in daten:
            fehler.append(f"Abschnitt {schluessel} fehlt")
    if daten["pruefsumme"] != pruefsumme(daten):
        fehler.append("Prüfsumme stimmt nicht")
    with np.load(W.DATEI) as d:
        if daten["vorrat_summe"] != str(d["pruefsumme"]):
            fehler.append("die Tabellen gehören zu einem anderen Vorrat")
    for z, liste in P.messzellen().items():
        fehlt = set(liste) - set(daten["zellen"].get(z, {}).get("methoden", {}))
        if fehlt:
            fehler.append(f"{z}: Verfahren fehlen {sorted(fehlt)[:3]}")
    for zelle, v in CHECK:
        M = daten["zellen"][zelle]["M"]
        neu = MS.zusammenfassen(MS.rechne(zelle, v, M, P.SEED_MESS, vorrat()))
        alt = daten["zellen"][zelle]["methoden"][v]
        abw = abs(neu["pcs"] - alt["pcs"]), abs(neu["eoc"] - alt["eoc"])
        print(f"{zelle} {v}: PCS {neu['pcs']:.4f} gegen {alt['pcs']:.4f}, EOC {neu['eoc']:.4f} gegen {alt['eoc']:.4f}")
        # letzte Binärstelle von Logarithmus und Kosinus kann einzelne Entscheidungen kippen
        if abw[0] > 0.003 or abw[1] > 0.01 * max(alt["eoc"], 0.05) + 0.003:
            fehler.append(f"{zelle} {v} weicht ab")
    print("OK" if not fehler else "FEHLER: " + "; ".join(fehler))
    return 1 if fehler else 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sekunden", type=float)
    p.add_argument("--zweitseed", type=float)
    p.add_argument("--frisch", type=int)
    p.add_argument("--frisch-zusatz", action="store_true")
    p.add_argument("--rueckfall", action="store_true")
    p.add_argument("--zusammen", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.sekunden:
        rechne_offene(a.sekunden)
    if a.zweitseed:
        zweitseed(a.zweitseed)
    if a.frisch is not None:
        frisch(a.frisch)
    if a.frisch_zusatz:
        frisch_zusatz()
    if a.rueckfall:
        rueckfall()
    if a.zusammen:
        zusammen()
    if a.check:
        sys.exit(pruefe())
