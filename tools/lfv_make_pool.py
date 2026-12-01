"""Erzeugt die eingefrorenen Vorräte `data/lfv_vorrat.npz` (unabhängig und mit gemeinsamen Zufallszahlen je Zweck, je 40 000 Schichten × 15 Verteilungen).

    python tools/lfv_make_pool.py            # neu erzeugen (zwei bis drei Minuten)
    python tools/lfv_make_pool.py --check    # Form, Prüfsumme, Wahrheit, Verschiebung gegen 4 Standardfehler und eine neu gerechnete Teilmenge"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import lfv_crn as CRN  # noqa: E402
import lfv_vehikel as V  # noqa: E402
import lfv_vorrat as W  # noqa: E402

CHECK_SPALTEN = (0, 7, 14)
CHECK_BLOECKE = (0, 11, 19)


def block_unabhaengig(s, b: int):
    return V.simuliere_schichten(s, W.BLOCK, W.VORRAT_SEED, b)[0]


def block_gemeinsam(s, b: int):
    return CRN.simuliere_schichten_crn(s, np.arange(b * W.BLOCK, (b + 1) * W.BLOCK), W.VORRAT_SEED)[0]


ERZEUGER = {"unabhaengig": block_unabhaengig, "gemeinsam": block_gemeinsam}


def bericht(roh: dict, wahrheit):
    zeilen = []
    for modus in W.MODI:
        x = roh[modus].astype(np.float64)
        se = x.std(axis=0, ddof=1) / np.sqrt(x.shape[0])
        v = x.mean(axis=0) - wahrheit
        kor = np.corrcoef(x.T)[np.triu_indices(x.shape[1], 1)]
        zeilen.append((modus, float(np.abs(v).max()), float(np.abs(v / se).max())))
        print(f"{modus}: größte Verschiebung {np.abs(v).max():.4f}, größtes |z| {np.abs(v / se).max():.2f}; "
              f"Korrelation zwischen Verteilungen: Median {np.median(kor):.3f}, von {kor.min():.3f} bis {kor.max():.3f}")
    return zeilen


def erzeuge():
    vert = W.verteilungen()
    wahrheit = V.wahrheit_alle(vert)
    t0 = time.time()
    roh = {}
    for modus in W.MODI:
        feld = np.empty((W.ZEILEN, len(vert)), dtype=np.float32)
        for i, s in enumerate(vert):
            feld[:, i] = np.concatenate([ERZEUGER[modus](s, b) for b in range(W.ZEILEN // W.BLOCK)])
            print(f"{modus} {V.name(s)}  Mittel {feld[:, i].mean():9.3f}  exakt {wahrheit[i]:9.3f}  ({time.time() - t0:.0f} s)", flush=True)
        roh[modus] = feld
    zeilen = bericht(roh, wahrheit)
    if max(z for _, _, z in zeilen) >= 4.0:
        raise SystemExit("FEHLER: eine nötige Verschiebung ist 4 Standardfehler oder mehr")
    W.DATEI.parent.mkdir(exist_ok=True)
    np.savez_compressed(W.DATEI, kosten_unabhaengig=roh["unabhaengig"], kosten_gemeinsam=roh["gemeinsam"], wahrheit=wahrheit,
                        pruefsumme=np.array(W.pruefsumme(roh["unabhaengig"], roh["gemeinsam"])), seed=np.array(W.VORRAT_SEED))
    print(f"geschrieben: {W.DATEI} ({W.DATEI.stat().st_size / 1e6:.2f} MB, {time.time() - t0:.0f} s)")


def pruefe() -> int:
    fehler = []
    with np.load(W.DATEI) as d:
        roh = {m: d[f"kosten_{m}"] for m in W.MODI}
        wahrheit, summe, seed = d["wahrheit"], str(d["pruefsumme"]), int(d["seed"])
    vert = W.verteilungen()
    for m in W.MODI:
        if roh[m].shape != (W.ZEILEN, len(vert)) or roh[m].dtype != np.float32:
            fehler.append(f"Datenform {m} {roh[m].shape} {roh[m].dtype}")
    if W.pruefsumme(roh["unabhaengig"], roh["gemeinsam"]) != summe:
        fehler.append("Prüfsumme stimmt nicht")
    if seed != W.VORRAT_SEED:
        fehler.append("anderer Zufalls-Seed")
    if not np.allclose(V.wahrheit_alle(vert), wahrheit, rtol=0, atol=1e-8):
        fehler.append("gespeicherte Wahrheit weicht ab")
    for m in W.MODI:
        for i, b in zip(CHECK_SPALTEN, CHECK_BLOECKE):
            neu = ERZEUGER[m](vert[i], b)
            alt = roh[m][b * W.BLOCK:(b + 1) * W.BLOCK, i]
            # numpy-Logarithmus kann in der letzten Binärstelle abweichen: einzelne Schichten dürfen sich unterscheiden
            anteil = np.mean(np.abs(neu.astype(np.float32) - alt) > 1e-3)
            print(f"{m} {V.name(vert[i])} Block {b}: Anteil abweichender Schichten {anteil:.4f}, Mittel {neu.mean():.3f} gegen {alt.mean():.3f}")
            if anteil > 0.01:
                fehler.append(f"{m} Block {b} von {V.name(vert[i])} weicht ab")
    if max(z for _, _, z in bericht(roh, wahrheit)) >= 4.0:
        fehler.append("Verschiebung ab 4 Standardfehlern")
    print("OK" if not fehler else "FEHLER: " + "; ".join(fehler))
    return 1 if fehler else 0


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(pruefe())
    erzeuge()
