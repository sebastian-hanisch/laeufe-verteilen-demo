"""Kopierte Dateien stimmen mit ihrer Quelle überein, wenn die Quelle neben dem Repo liegt (sonst übersprungen).

* lfv_rng.py, lfv_quellen.py, lfv_vehikel.py: Kopien aus auswahlzusage-demo, nur das Präfix ersetzt.
* lfv_rng.py enthält die wörtliche SplitMix64-Vorlage des Website-Repos.
* modul_frisch.py und seine Tests: wörtliche Kopie aus taktik-muster-demo."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ZUSAGE = ROOT.parent / "auswahlzusage-demo"
VORLAGE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"
TAKTIK = ROOT.parent / "taktik-muster-demo"


def _text(pfad: Path) -> str:
    return pfad.read_bytes().decode("utf-8").replace("\r\n", "\n")


@pytest.mark.parametrize("name", ["rng", "quellen", "vehikel"])
def test_modul_ist_eine_kopie_aus_der_ersten_demo(name):
    quelle = ZUSAGE / f"asz_{name}.py"
    if not quelle.is_file():
        pytest.skip("Quelle liegt nicht neben dem Repo")
    assert _text(ROOT / f"lfv_{name}.py") == _text(quelle).replace("asz_", "lfv_")


@pytest.mark.skipif(not VORLAGE.is_file(), reason="Vorlage liegt nicht neben dem Repo")
def test_splitmix64_teil_ist_woertlich_die_vorlage():
    marke = "MASK = (1 << 64) - 1"
    vorlage = _text(VORLAGE)
    vorlage = vorlage[vorlage.index(marke):].strip()
    kopie = _text(ROOT / "lfv_rng.py")
    kopie = kopie[kopie.index(marke):kopie.index("# --- vektorisierte Fassung")].strip()
    assert kopie == vorlage


@pytest.mark.skipif(not (TAKTIK / "modul_frisch.py").is_file(), reason="taktik-muster-demo liegt nicht neben dem Repo")
def test_modul_frisch_ist_eine_kopie():
    assert _text(ROOT / "modul_frisch.py") == _text(TAKTIK / "modul_frisch.py")
    assert _text(ROOT / "tests" / "test_modul_frisch.py").startswith(_text(TAKTIK / "tests" / "test_modul_frisch.py").strip())
