"""Eingefrorene Vorräte an simulierten Schichten der Lkw-Abfertigung (15 Verteilungen mit mindestens zwei Kräften je Stufe).

`data/lfv_vorrat.npz` enthält zwei Vorräte mit je 40 000 Schichten × 15 Verteilungen (Kosten, float32):
* „unabhaengig“: jede Schicht jeder Verteilung hat eigene Zufallszahlen (`lfv_vehikel`).
* „gemeinsam“: gemeinsame Zufallszahlen, je Zweck ein eigener Strom (`lfv_crn`); Zeile r ist für alle Verteilungen dieselbe Schicht.
Erzeugt von `tools/lfv_make_pool.py`. Beim Laden wird **jede Spalte auf die exakte Wahrheit verschoben**: Form, Streuung und Korrelation bleiben, der
Spaltenmittelwert wird exakt. Ohne Verschiebung wäre bei 40 000 Zeilen nicht sicher, welche der beiden besten Verteilungen im Vorrat die beste ist
(sie liegen 0,111 auseinander).

Die Verfahren ziehen mit Zurücklegen. Unabhängig: je Verteilung ein eigener Zeilenindex. Gemeinsam: in Lauf j alle Verteilungen dieselbe Zeile."""

import hashlib
from pathlib import Path

import numpy as np

import lfv_quellen as Q
import lfv_vehikel as V

DATEI = Path(__file__).resolve().parent / "data" / "lfv_vorrat.npz"
ZEILEN = 40_000
BLOCK = 2_000
VORRAT_SEED = 20261204
MODI = ("unabhaengig", "gemeinsam")
K_LKW = 15


def verteilungen():
    return V.verteilungen(K_LKW)


def namen():
    return [V.name(s) for s in verteilungen()]


def verschiebe_auf_wahrheit(kosten, wahrheit):
    """Spalten so verschieben, dass ihr Mittelwert der exakten Wahrheit entspricht. Gibt (verschobene Werte, Verschiebung je Spalte) zurück."""
    kosten = np.asarray(kosten, dtype=np.float64)
    verschiebung = np.asarray(wahrheit, dtype=np.float64) - kosten.mean(axis=0)
    return kosten + verschiebung, verschiebung


def pruefsumme(*felder) -> str:
    h = hashlib.sha256()
    for f in felder:
        h.update(np.ascontiguousarray(f, dtype=np.float32).tobytes())
    return h.hexdigest()


class Vorrat:
    """Geladene Vorräte. `kosten[modus]` hat die Form (40 000, 15), Spalten in der Reihenfolge von `verteilungen()`."""

    def __init__(self, roh: dict, wahrheit, verschieben: bool = True):
        self.wahrheit = np.asarray(wahrheit, dtype=np.float64)
        self.kosten, self.verschiebung, self.standardfehler = {}, {}, {}
        for modus in MODI:
            x = np.asarray(roh[modus], dtype=np.float64)
            self.standardfehler[modus] = x.std(axis=0, ddof=1) / np.sqrt(x.shape[0])
            if verschieben:
                self.kosten[modus], self.verschiebung[modus] = verschiebe_auf_wahrheit(x, self.wahrheit)
            else:
                self.kosten[modus], self.verschiebung[modus] = x, np.zeros(self.wahrheit.size)

    def ertrag(self, modus: str):
        return V.ertrag(self.kosten[modus])

    def wahrheit_ertrag(self):
        return V.ertrag(self.wahrheit)

    def quelle(self, modus: str, seed: int):
        """Beobachtungsquelle (Ziehen mit Zurücklegen); Erträge."""
        return Q.VorratQuelle(self.ertrag(modus), seed, gemeinsam=modus == "gemeinsam")

    def korrelation(self, modus: str):
        return np.corrcoef(self.kosten[modus].T)


def lade(pfad=DATEI, roh: bool = False) -> Vorrat:
    with np.load(pfad) as d:
        return Vorrat({m: d[f"kosten_{m}"] for m in MODI}, d["wahrheit"], verschieben=not roh)
