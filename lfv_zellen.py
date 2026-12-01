"""Welche Aufgaben, Verfahren und Wiederholungszahlen die eingefrorenen Tabellen enthalten (gemeinsam für Werkzeug, App und Tests)."""

import lfv_core as K

SEED_MESS = 20261211        # Zufalls-Seed aller gemessenen Zellen
SEED_STIMM = 20261212       # Zufalls-Seed zum Abstimmen (getrennt vom Messen)
SEED_ZWEIT = 20261213       # zweiter Mess-Seed: Gegenprobe der Zählung vorn / hinten
DELTA_LKW = 2.0             # PGS(2) an der Lkw-Abfertigung
SCHWELLE_PCS = 0.005        # synthetisch zusätzlich zu 2 Standardfehlern

GLEICH = "gleich/-/0"
STANDARD8 = (GLEICH, "ocba/eigen/5", "kg/student/5", "kg/eingesetzt/5", "toptwo/t/5", "toptwo/normal/5", "halving/runde/0", "halving/alle/0")
VOREINSTELLUNGEN = ("ocba/eigen/5", "kg/student/5", "toptwo/t/5", "halving/runde/0")      # „Standard“ in den Experimenten 4 und 5
FAMILIEN = ("ocba", "kg", "toptwo", "halving")

# zusätzliche Fassungen mit kurzem Anlauf auf den 32 festen Aufgaben
ANLAUF = ("ocba/eigen/2", "ocba/eigen/3", "ocba/gepoolt/2", "kg/eingesetzt/2", "kg/eingesetzt/3", "kg/student/3",
          "toptwo/normal/2", "toptwo/normal/3", "toptwo/t/3")

N0_RASTER = (2, 3, 5, 10, 20)
BUDGET_RASTER = (10, 20, 30, 50, 100)
E1_K = (5, 10, 20)
E1_JE = (10, 20, 30)
LAGEN_KURVE = ("unguenstig", "gestreut")
RAND_N0 = (10, 20, 30, 50, 70, 90)


def syn(k: int, tk: int, lage: str, form: str = "normal") -> str:
    return f"syn_k{k}_tk{tk}_{lage}_{form}"


def veh(tk: int, modus: str) -> str:
    return f"veh_tk{tk}_{modus}"


def zerlege(zelle: str) -> dict:
    teile = zelle.split("_")
    if teile[0] == "veh":
        return {"art": "veh", "k": 15, "tk": int(teile[1][2:]), "modus": teile[2]}
    return {"art": "syn", "k": int(teile[1][1:]), "tk": int(teile[2][2:]), "lage": teile[3], "form": teile[4]}


FESTE_LAGEN = ("unguenstig", "treppe", "gestreut", "ungleich")
FEST32 = tuple(syn(k, tk, lg) for k in (5, 20) for tk in (10, 30, 100) for lg in FESTE_LAGEN) + tuple(syn(100, tk, lg) for tk in (10, 30) for lg in FESTE_LAGEN)
WEITERE10 = tuple(syn(20, 30, lg, f) for lg in ("unguenstig", "gestreut") for f in ("exp+", "exp-", "logn+")) + tuple(
    syn(k, 30, lg) for k in (20, 5) for lg in ("laut", "leise"))
LKW3 = tuple(veh(tk, "unabhaengig") for tk in (10, 30, 100))
AUFGABEN = FEST32 + WEITERE10 + LKW3          # 45 verschiedene Aufgaben: 42 synthetische, 3 an der Lkw-Abfertigung
STRUKTUREN = ("unguenstig", "laut", "leise")  # Experiment 4 („gleich“ = gleiche Streuungen = ungünstigste Lage)
STRUKTUR_ZELLEN = tuple(syn(k, 30, s) for k in (5, 20) for s in STRUKTUREN)
CRN3 = tuple(veh(tk, "gemeinsam") for tk in (10, 30, 100))
ABSTIMM_ZELLEN = STRUKTUR_ZELLEN + LKW3 + CRN3
RAND_ZELLEN = (syn(5, 100, "unguenstig"), syn(20, 100, "unguenstig"))


def wiederholungen(zelle: str) -> int:
    z = zerlege(zelle)
    if z["art"] == "veh":
        return 4000 if z["tk"] == 100 else 10000
    if z["k"] == 100:
        return 1000
    if z["k"] == 20 and z["tk"] == 100:
        return 4000
    return 10000


def abstimm_wiederholungen(zelle: str) -> int:
    z = zerlege(zelle)
    if z["art"] == "veh":
        return 2000 if z["tk"] == 100 else 4000
    return 4000 if z["k"] == 5 else 2000


def zulaessig(schluessel: str, zelle: str) -> bool:
    z = zerlege(zelle)
    v = K.Verfahren.aus(schluessel)
    if v.regel in ("ocba", "kg", "toptwo") and v.n0 > z["tk"]:
        return False
    return K.zulaessig(v, z["k"], z["k"] * z["tk"])


def gitter(zelle: str, familie: str) -> tuple:
    """Das Raster, aus dem die abgestimmte Fassung eines Verfahrens gewählt wird (auf dem Abstimm-Seed)."""
    tk = zerlege(zelle)["tk"]
    n0s = (2, 3, 5, 7) if tk == 10 else tuple(n for n in N0_RASTER if n < tk)
    if familie == "halving":
        return ("halving/runde/0", "halving/alle/0") + tuple(f"halving/alle/{n}" for n in (2, 3, 5, 10) if n < tk)
    fassungen = K.FASSUNGEN[familie]
    return tuple(f"{familie}/{f}/{n}" for f in fassungen for n in n0s if not (familie == "kg" and f == "student" and n < 3))


def kurven_verfahren(lage: str) -> tuple:
    """Experiment 2: k = 10, 30 Läufe je Variante."""
    aus = [GLEICH, "halving/runde/0"]
    for n0 in N0_RASTER:
        aus += [f"ocba/eigen/{n0}", f"ocba/gepoolt/{n0}", f"kg/eingesetzt/{n0}", f"toptwo/t/{n0}", f"halving/alle/{n0}"]
        if n0 >= 3:
            aus.append(f"kg/student/{n0}")
    return tuple(aus)


BUDGET_VERFAHREN = (GLEICH, "ocba/eigen/5", "ocba/eigen/2", "kg/student/5", "kg/eingesetzt/2", "toptwo/t/5", "toptwo/t/2", "halving/runde/0")
E1_VERFAHREN = STANDARD8 + ("ocba/gepoolt/5",)
ZWEIT_VERFAHREN = (GLEICH, "ocba/eigen/5", "kg/student/5", "toptwo/t/5", "halving/runde/0")


def zweit_aufgaben() -> tuple:
    """Die Aufgaben der Gegenprobe mit zweitem Seed: alle 45 außer den acht mit k = 100."""
    return tuple(z for z in AUFGABEN if zerlege(z)["k"] != 100)


def messzellen() -> dict:
    """Zelle -> geordnete Liste aller auf dem Mess-Seed zu rechnenden Verfahren (ohne die abgestimmten, die erst nach dem Abstimmen feststehen)."""
    aus: dict = {}

    def dazu(zelle, verfahren):
        liste = aus.setdefault(zelle, [])
        for v in verfahren:
            if v not in liste and zulaessig(v, zelle):
                liste.append(v)

    for z in AUFGABEN:
        dazu(z, STANDARD8)
    for z in FEST32:
        dazu(z, ANLAUF)
    for lg in LAGEN_KURVE:
        dazu(syn(10, 30, lg), kurven_verfahren(lg))
        for tk in BUDGET_RASTER:
            dazu(syn(10, tk, lg), BUDGET_VERFAHREN)
        for k in E1_K:
            for tk in E1_JE:
                dazu(syn(k, tk, lg), E1_VERFAHREN)
    for z in CRN3 + STRUKTUR_ZELLEN:
        dazu(z, STANDARD8)
    return aus


def abstimmjobs() -> list:
    """(Zelle, Verfahren) auf dem Abstimm-Seed."""
    jobs = [(z, v) for z in ABSTIMM_ZELLEN for f in FAMILIEN for v in gitter(z, f) if zulaessig(v, z)]
    jobs += [(z, f"ocba/eigen/{n}") for z in RAND_ZELLEN for n in RAND_N0 if zulaessig(f"ocba/eigen/{n}", z)]
    return jobs


# Sichtbare Namen der Verfahren und Fassungen (App, Tabellen, Verdikte)
REGEL_NAMEN = {"gleich": "gleich verteilt", "ocba": "OCBA", "kg": "Knowledge Gradient", "toptwo": "Top-Two", "halving": "Sequential Halving"}
FASSUNG_NAMEN = {("ocba", "eigen"): "eigene Varianz", ("ocba", "gepoolt"): "gepoolte Varianz",
                 ("kg", "student"): "Student", ("kg", "eingesetzt"): "eingesetzte Varianz", ("kg", "gepoolt"): "gepoolte Varianz",
                 ("toptwo", "t"): "t-Posterior", ("toptwo", "normal"): "Normal-Posterior", ("toptwo", "gepoolt"): "gepoolte Varianz",
                 ("halving", "runde"): "je Runde", ("halving", "alle"): "alle Läufe"}
KURZ_REGEL = {"gleich": "gleich verteilt", "ocba": "OCBA", "kg": "KG", "toptwo": "Top-Two", "halving": "Sequential Halving"}


def name(schluessel: str, mit_n0: bool = True, kurz: bool = False) -> str:
    """„KG (Student, n0 = 5)“."""
    v = K.Verfahren.aus(schluessel)
    kopf = (KURZ_REGEL if kurz else REGEL_NAMEN)[v.regel]
    if v.regel == "gleich":
        return kopf
    teile = [FASSUNG_NAMEN[(v.regel, v.fassung)]]
    if mit_n0:
        if v.regel == "halving":
            if v.n0:
                teile.append(f"Vorlauf {v.n0}")
        else:
            teile.append(f"n0 = {v.n0}")
    return f"{kopf} ({', '.join(teile)})"


def gepoolt(schluessel: str) -> bool:
    return "/gepoolt/" in schluessel


def annahme_gleiche_streuung_gilt(zelle: str) -> bool:
    """Haben alle Varianten dieser Zelle dieselbe Streuung (Annahme der gepoolten Varianz)?"""
    z = zerlege(zelle)
    return z["art"] == "syn" and z["lage"] in ("unguenstig", "treppe", "gestreut")

