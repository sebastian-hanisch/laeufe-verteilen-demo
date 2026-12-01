"""Die eingefrorenen Dateien: Form, Prüfsumme, Zusammengehörigkeit, Vollständigkeit und eine kleine neu gerechnete Teilmenge (Band, nicht bitgenau)."""

import hashlib
import json

import numpy as np
import pytest

import lfv_messung as MS
import lfv_zellen as P
import lfv_vorrat as W


def test_vorrat_form_pruefsumme_und_wahrheit():
    with np.load(W.DATEI) as d:
        a, b, wahrheit, summe = d["kosten_unabhaengig"], d["kosten_gemeinsam"], d["wahrheit"], str(d["pruefsumme"])
    assert a.shape == b.shape == (W.ZEILEN, 15) and a.dtype == b.dtype == np.float32
    assert W.pruefsumme(a, b) == summe
    import lfv_vehikel as V

    assert np.allclose(V.wahrheit_alle(W.verteilungen()), wahrheit, atol=1e-8)
    for x in (a, b):
        x = x.astype(np.float64)
        z = (x.mean(axis=0) - wahrheit) / (x.std(axis=0, ddof=1) / np.sqrt(x.shape[0]))
        assert np.abs(z).max() < 4.0                          # nötige Verschiebung unter 4 Standardfehlern
    assert W.DATEI.stat().st_size < 5_000_000


def test_geladener_vorrat_hat_die_exakten_spaltenmittel(vorrat):
    for modus in W.MODI:
        assert np.allclose(vorrat.kosten[modus].mean(axis=0), vorrat.wahrheit, atol=1e-8)
    roh = W.lade(roh=True)
    assert not np.allclose(roh.kosten["unabhaengig"].mean(axis=0), roh.wahrheit, atol=1e-3)


def test_gemeinsame_quelle_zieht_je_lauf_dieselbe_schicht(vorrat):
    import lfv_quellen as Q

    q = vorrat.quelle("gemeinsam", 3)
    x = Q.block(q, np.arange(3), 15, 0, 50)
    kosten = vorrat.ertrag("gemeinsam")
    for m in range(3):
        for j in (0, 7, 49):
            zeile = np.flatnonzero((kosten == x[m, :, j]).all(axis=1))
            assert zeile.size >= 1
    u = Q.block(vorrat.quelle("unabhaengig", 3), np.arange(3), 15, 0, 400)
    gem = Q.block(q, np.arange(3), 15, 0, 400)
    korr_u = np.corrcoef(u[0])[np.triu_indices(15, 1)]
    korr_g = np.corrcoef(gem[0])[np.triu_indices(15, 1)]
    assert np.median(korr_g) > 0.7 and abs(np.median(korr_u)) < 0.1


def test_tabellen_pruefsumme_und_vorrat(tabellen):
    ohne = {k: v for k, v in tabellen.items() if k != "pruefsumme"}
    assert hashlib.sha256(json.dumps(ohne, sort_keys=True).encode("utf-8")).hexdigest() == tabellen["pruefsumme"]
    with np.load(W.DATEI) as d:
        assert tabellen["vorrat_summe"] == str(d["pruefsumme"])
    assert tabellen["seed_mess"] == P.SEED_MESS != tabellen["seed_stimm"] == P.SEED_STIMM


def test_tabellen_enthalten_alle_vorgesehenen_zellen(tabellen):
    for zelle, verfahren in P.messzellen().items():
        vorhanden = tabellen["zellen"][zelle]["methoden"]
        assert set(verfahren) <= set(vorhanden), zelle
        assert tabellen["zellen"][zelle]["M"] == P.wiederholungen(zelle)
    for zelle in P.ABSTIMM_ZELLEN:
        for familie, wahl in tabellen["abgestimmt"][zelle].items():
            assert wahl in P.gitter(zelle, familie) and wahl in tabellen["zellen"][zelle]["methoden"]
        assert zelle in tabellen["paare"]


def test_die_abgestimmte_fassung_ist_die_beste_auf_dem_abstimm_seed(tabellen):
    for zelle in P.ABSTIMM_ZELLEN:
        lkw = zelle.startswith("veh")
        for familie, wahl in tabellen["abgestimmt"][zelle].items():
            werte = tabellen["stimm"][zelle]
            raster = [v for v in P.gitter(zelle, familie) if v in werte]
            if lkw:
                assert werte[wahl]["eoc"] <= min(werte[v]["eoc"] for v in raster) + 1e-6, (zelle, familie)
            else:
                assert werte[wahl]["pcs"] >= max(werte[v]["pcs"] for v in raster) - 1e-6, (zelle, familie)


@pytest.mark.parametrize("zelle,schluessel", [("syn_k5_tk10_unguenstig_normal", "ocba/eigen/5"), ("syn_k5_tk10_unguenstig_normal", "kg/student/5"),
                                              ("syn_k5_tk10_gestreut_normal", "halving/runde/0"), ("veh_tk10_gemeinsam", "ocba/eigen/5")])
def test_neu_gerechnete_zelle_im_band(tabellen, vorrat, zelle, schluessel):
    """Kleine Teilmenge der Wiederholungen neu gerechnet (dieselben Ströme wie die ersten Wiederholungen der eingefrorenen Zelle); Band statt bitgenau."""
    M = 2000
    neu = MS.zusammenfassen(MS.rechne(zelle, schluessel, M, P.SEED_MESS, vorrat))
    alt = tabellen["zellen"][zelle]["methoden"][schluessel]
    assert neu["pcs"] == pytest.approx(alt["pcs"], abs=4 * (alt["se_pcs"] * (tabellen["zellen"][zelle]["M"] / M) ** 0.5) + 0.002)
    assert neu["eoc"] == pytest.approx(alt["eoc"], abs=4 * (alt["se_eoc"] * (tabellen["zellen"][zelle]["M"] / M) ** 0.5) + 0.002)
