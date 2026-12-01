"""Frisch simulierte Läufe dürfen nicht die Vorratsschichten sein. Hier gibt es keinen Live-Knopf für frische Schichten: Die frische Gegenprobe wird nur vom
Werkzeug mit festen Seeds gerechnet. Geprüft wird, dass das so ist, dass ihre Ströme auch bei gleichem Seed andere sind als die der Vorräte und dass kein
Zufalls-Seed der Seitenleiste einen Seed der Vorräte oder der vorgerechneten Messungen treffen kann."""

import re
from pathlib import Path

import numpy as np

import lfv_constants as C
import lfv_crn as CRN
import lfv_frisch as F
import lfv_rng as R
import lfv_vehikel as V
import lfv_vorrat as W
import lfv_zellen as P

ROOT = Path(__file__).resolve().parent.parent


def test_die_app_simuliert_keine_frischen_schichten():
    """Kein Modul der App importiert die frische Quelle oder den Ereignissimulator mit gemeinsamen Zufallszahlen."""
    benutzer = {p.name for p in ROOT.glob("*.py") if re.search(r"^\s*(import lfv_frisch|from lfv_frisch)", p.read_text(encoding="utf-8"), re.M)}
    assert benutzer == set()


def test_seeds_der_vorraete_und_messungen_sind_nicht_waehlbar():
    feste = (W.VORRAT_SEED, P.SEED_MESS, P.SEED_STIMM, P.SEED_ZWEIT)
    assert len(set(feste)) == len(feste) and min(feste) > C.SEED_MAX and C.DEFAULT_SEED <= C.SEED_MAX


def test_frische_stroeme_sind_auch_bei_gleichem_seed_andere_als_die_der_vorraete():
    assert F.ZWECK_FRISCH not in (CRN.ZWECK_CRN, V.ZWECK_SIMULATION)
    ids = np.arange(200)
    for seed in (W.VORRAT_SEED, P.SEED_MESS, 777, C.DEFAULT_SEED):
        vorrat = CRN.stroeme(seed, ids)
        assert not np.isin(F.frische_stroeme(seed, ids, None), vorrat).any()
        for v in (0, 7):
            assert not np.isin(F.frische_stroeme(seed, ids, v), vorrat).any()
    # unabhängiger Vorrat: je Verteilung und Block ein Strom aus eigenem Zweck
    unabhaengig = np.array([int(R.strom_start(W.VORRAT_SEED, V.ZWECK_SIMULATION, s[0] * 100 + s[1] * 10 + s[2], b))
                            for s in W.verteilungen() for b in range(W.ZEILEN // W.BLOCK)], dtype=np.uint64)
    assert not np.isin(F.frische_stroeme(W.VORRAT_SEED, ids, 0), unabhaengig).any()


def test_frische_schichten_mit_dem_seed_des_vorrats_sind_nicht_die_vorratszeilen():
    q = F.FrischQuelle(W.VORRAT_SEED, "gemeinsam", 1, block=40)
    var = np.arange(15)[None, :]
    frisch = -q.aus_start(q.starts(np.zeros((40, 1)), var), var, np.arange(40)[:, None], np.zeros((40, 1), dtype=np.int64))
    vorrat = W.lade(roh=True).kosten["gemeinsam"][:40]
    assert frisch.shape == vorrat.shape and np.mean(np.isclose(frisch, vorrat, rtol=1e-5, atol=1e-4)) < 0.05
