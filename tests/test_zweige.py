"""Zweig-Tests: jede Fassung und jede Einstellung weicht auf mindestens einer Instanz von ihrer Nachbarin ab (sonst läuft sie nie)."""

import numpy as np
import pytest

import lfv_aufgaben as A
import lfv_core as K

PAARE = [("ocba/eigen/5", "ocba/gepoolt/5"), ("ocba/eigen/2", "ocba/eigen/5"), ("kg/student/5", "kg/eingesetzt/5"), ("kg/eingesetzt/5", "kg/gepoolt/5"),
         ("toptwo/t/5", "toptwo/normal/5"), ("toptwo/normal/5", "toptwo/gepoolt/5"), ("halving/runde/0", "halving/alle/0"), ("halving/alle/0", "halving/alle/3"),
         ("gleich/-/0", "ocba/eigen/5"), ("ocba/eigen/5", "kg/student/5"), ("kg/student/5", "toptwo/t/5")]


@pytest.mark.parametrize("a,b", PAARE)
def test_fassungen_verteilen_verschieden(a, b):
    mu, sigma = A.aufgabe("ungleich", 8, 200, 12)
    q = A.FormQuelle(mu, sigma, 12)
    x = K.lauf(K.Verfahren.aus(a), q, 200, 8, 240, seed=12)
    y = K.lauf(K.Verfahren.aus(b), q, 200, 8, 240, seed=12)
    assert not np.array_equal(x.n, y.n), (a, b)


def test_unabhaengig_und_gemeinsam_sind_verschiedene_quellen(vorrat):
    for key in ("gleich/-/0", "halving/runde/0", "ocba/eigen/5"):
        v = K.Verfahren.aus(key)
        a = K.lauf(v, vorrat.quelle("unabhaengig", 5), 300, 15, 450, seed=5)
        b = K.lauf(v, vorrat.quelle("gemeinsam", 5), 300, 15, 450, seed=5)
        assert not np.array_equal(a.wahl, b.wahl)


def test_zufalls_seed_aendert_die_auswahlen_und_ist_wiederholbar():
    mu, sigma = A.aufgabe("unguenstig", 10, 100, 1)
    a = K.lauf(K.Verfahren("ocba", "eigen", 5), A.FormQuelle(mu, sigma, 1), 100, 10, 300, seed=1)
    b = K.lauf(K.Verfahren("ocba", "eigen", 5), A.FormQuelle(mu, sigma, 1), 100, 10, 300, seed=1)
    c = K.lauf(K.Verfahren("ocba", "eigen", 5), A.FormQuelle(mu, sigma, 2), 100, 10, 300, seed=2)
    assert np.array_equal(a.n, b.n) and not np.array_equal(a.n, c.n)
