"""Konstanten: Beispiele, Verfahren, Regler-Grenzen, Farben, Presets und Erklärtexte."""

SEED_MAX, DEFAULT_SEED = 999999, 35

# Beispiele der Seitenleiste (gelten für den Lauf oben)
LAGEN = ("unguenstig", "gestreut", "laut", "leise", "lkw", "lkw_crn")
LAGE_NAMEN = {"unguenstig": "Beste knapp vorn (ungünstigste Lage)", "gestreut": "Gestreute Mittel", "laut": "Beste streut laut", "leise": "Beste streut leise",
              "lkw": "Lkw-Abfertigung, unabhängige Läufe", "lkw_crn": "Lkw-Abfertigung, gemeinsame Zufallszahlen"}
LAGE_KURZ = {
    "unguenstig": "Eine Variante liegt 0,5 vorn, alle anderen gleich; jeder Lauf streut mit 1 (normal).",
    "gestreut": "Die wahren Mittel sind zufällig gezogen (Normalverteilung mit Streuung 0,5); jeder Lauf streut mit 1.",
    "laut": "Eine Variante 0,5 vorn, ihre Läufe streuen mit 2, die der anderen mit 0,5.",
    "leise": "Eine Variante 0,5 vorn, ihre Läufe streuen mit 0,5, die der anderen mit 2.",
    "lkw": "15 Verteilungen von 10 Arbeitskräften; ein Lauf ist eine 8-Stunden-Schicht aus dem Vorrat, jede Verteilung mit eigenen Schichten.",
    "lkw_crn": "Wie Lkw-Abfertigung, aber Lauf j ist für alle Verteilungen dieselbe Schicht (je Zweck ein eigener Zufallsstrom).",
}
K_WERTE = (5, 10, 20)
JE_WERTE = (10, 20, 30, 50, 100)
N0_WERTE = (2, 3, 5, 10, 20)
DEFAULT_LAGE, DEFAULT_K, DEFAULT_JE, DEFAULT_N0 = "unguenstig", 10, 30, 5

# Verfahren mit Fassung (ohne n0)
VERFAHREN = ("gleich", "ocba/eigen", "ocba/gepoolt", "kg/student", "kg/eingesetzt", "toptwo/t", "halving/runde", "halving/alle")
VERFAHREN_NAMEN = {
    "gleich": "gleich verteilt", "ocba/eigen": "OCBA, eigene Varianz", "ocba/gepoolt": "OCBA, gepoolte Varianz",
    "kg/student": "Knowledge Gradient, Student", "kg/eingesetzt": "Knowledge Gradient, eingesetzte Varianz", "toptwo/t": "Top-Two, t-Posterior",
    "halving/runde": "Sequential Halving, je Runde", "halving/alle": "Sequential Halving, alle Läufe",
}
DEFAULT_VERFAHREN = "ocba/eigen"
MIT_N0 = ("ocba/eigen", "ocba/gepoolt", "kg/student", "kg/eingesetzt", "toptwo/t")

# Beschreibungen für die Erklärtabelle und unter der Auswahl
VERFAHREN_TEXT = {
    "gleich": ("Jede Variante bekommt T/k Läufe, ein Rest geht an zufällige Varianten.", "Vergleichsgröße", "kein n0"),
    "ocba/eigen": ("Nach n0 Läufen je Variante geht jeder weitere Lauf dorthin, wo die Zahl der Läufe am weitesten unter dem OCBA-Sollanteil liegt. Der Sollanteil wächst mit der "
                   "Streuung und fällt mit dem Quadrat des Abstands zur Besten. Jede Variante hat ihre eigene Stichprobenvarianz.",
                   "keine Zusage; Heuristik aus einer Näherung mit bekannten Parametern", "n0 Läufe je Variante"),
    "ocba/gepoolt": ("Wie OCBA, aber mit einer gemeinsam geschätzten Varianz für alle Varianten. Das setzt gleiche Streuungen voraus.",
                     "keine Zusage; Annahme gleicher Streuungen", "n0 Läufe je Variante"),
    "kg/student": ("Der nächste Lauf geht an die Variante, bei der ein einzelner Lauf den erwarteten Wert der Wahl am meisten hebt (Knowledge Gradient). "
                   "Rechnet mit der Student-Verteilung, weil die Varianz geschätzt ist; braucht n0 ≥ 3.",
                   "keine Zusage; die Sätze der Originalarbeit gelten für bekannte Varianz", "n0 Läufe je Variante (mindestens 3)"),
    "kg/eingesetzt": ("Wie Knowledge Gradient, aber die Stichprobenvarianz steht in der Formel für bekannte Varianz (Normalverteilung).",
                      "keine Zusage; die Sätze gelten nur für bekannte Varianz", "n0 Läufe je Variante"),
    "toptwo/t": ("Aus der t-Posterior jeder Variante wird ein Wert gezogen; I ist die Variante mit dem größten. Mit Wahrscheinlichkeit ½ bekommt I den Lauf, sonst wird neu "
                 "gezogen, bis eine andere Variante J vorn liegt, und J bekommt ihn. Nach 16 Neuziehungen ohne Erfolg wird J nach einer Näherung gezogen.",
                 "keine Zusage; Russos Aussagen betreffen die Posterior unter anderen Annahmen", "n0 Läufe je Variante"),
    "halving/runde": ("In ⌈log2 k⌉ Runden bekommt jede verbliebene Variante gleich viele neue Läufe; danach bleibt die bessere Hälfte. Gezählt werden nur die Läufe der Runde "
                      "(Original nach Karnin, Koren und Somekh).", "Fehlerschranke nur für Werte in [0, 1]; die Normalläufe hier liegen außerhalb", "kein n0"),
    "halving/alle": ("Wie Sequential Halving, aber für die Rangfolge zählen alle bisherigen Läufe einer Variante (Abwandlung).",
                     "keine Zusage; Abwandlung", "kein n0 (in der abgestimmten Fassung auch mit Vorlauf)"),
}
WEITERE_TEXT = {
    "Top-Two, Normal-Posterior": "Wie Top-Two, aber mit einer Normal-Posterior aus der Stichprobenvarianz. Nur in vorgerechneten Tabellen.",
    "KG und Top-Two, gepoolte Varianz": "Mit einer gemeinsamen Varianz (setzt gleiche Streuungen voraus). Nur als abgestimmte Fassung in vorgerechneten Tabellen.",
    "Sequential Halving mit Vorlauf": ("Erst n0 Läufe je Variante, dann Halbieren mit dem Rest, alle Läufe zählen. Nicht in der Seitenleiste; in "
                                       "Experiment 2 (dort auch eine Auswahl live) und in vorgerechneten Tabellen."),
}

# Experimente
E1_LAGEN = ("unguenstig", "gestreut")
E1_LAGE_NAMEN = {"unguenstig": "ungünstigste Lage", "gestreut": "gestreute Mittel"}
E1_M = 200
E1_JE_MIN, E1_JE_MAX = 10, 30
E2_FASSUNGEN = ("ocba/eigen", "ocba/gepoolt", "kg/student", "kg/eingesetzt", "toptwo/t", "halving/alle")
E2_FASSUNG_NAMEN = {**{f: VERFAHREN_NAMEN[f] for f in E2_FASSUNGEN}, "halving/alle": "Sequential Halving, Vorlauf n0, alle Läufe"}
E3_N0 = (2, 5)
E4_STRUKTUREN = ("unguenstig", "laut", "leise")
E4_NAMEN = {"unguenstig": "gleiche Streuungen", "laut": "beste laut", "leise": "beste leise"}
E4_K = (5, 20)
E5_MODI = ("unabhaengig", "gemeinsam")
E5_MODUS_NAMEN = {"unabhaengig": "unabhängige Läufe", "gemeinsam": "gemeinsame Zufallszahlen"}
E5_JE = (10, 30, 100)
EINSTELLUNGEN = ("standard", "abgestimmt")
EINSTELLUNG_NAMEN = {"standard": "Standard", "abgestimmt": "abgestimmt"}

FARBEN = {"gleich": "#8c8c8c", "ocba": "#4c78a8", "kg": "#f58518", "toptwo": "#54a24b", "halving": "#b279a2"}
FARBE_BESTE = "#2F6B65"
FARBE_NAECHSTE = "#e45756"
FARBE_ANDERE = "rgba(150,150,150,0.6)"


def _preset(**kw):
    basis = {"lage": DEFAULT_LAGE, "k": DEFAULT_K, "je": DEFAULT_JE, "verfahren": DEFAULT_VERFAHREN, "n0": DEFAULT_N0, "seed": DEFAULT_SEED,
             "e1_lage": "unguenstig", "e1_k": 10, "e1_je": 30, "e1_verfahren": "ocba/eigen",
             "e2_n0": 5, "e2_lage": "unguenstig", "e2_fassung": "ocba/eigen",
             "e3_je": 30, "e3_lage": "unguenstig", "e3_n0": 5,
             "e4_struktur": "unguenstig", "e4_k": 20,
             "e5_modus": "unabhaengig", "e5_je": 30, "e5_einstellung": "standard"}
    basis.update(kw)
    return basis


PRESETS = {
    "Beste knapp vorn": _preset(),
    "Zu kurzer Anlauf": _preset(n0=2, e2_n0=2, e3_n0=2),
    "Gestreut": _preset(lage="gestreut", n0=2, e1_lage="gestreut", e2_lage="gestreut", e2_n0=2, e3_lage="gestreut", e3_n0=2),
    "Beste streut laut (20)": _preset(lage="laut", k=20, verfahren="halving/runde", e1_k=20, e1_verfahren="halving/runde", e4_struktur="laut"),
    "Beste streut leise (20)": _preset(lage="leise", k=20, verfahren="toptwo/t", e1_k=20, e1_verfahren="toptwo/t", e4_struktur="leise"),
    "Lkw-Abfertigung": _preset(lage="lkw", verfahren="kg/student"),
    "Lkw, gemeinsame Zufallszahlen": _preset(lage="lkw_crn", verfahren="halving/runde", e5_modus="gemeinsam"),
}
PRESET_HELP = {
    "Beste knapp vorn": "10 Varianten, die beste 0,5 vorn, 30 Läufe je Variante, OCBA mit n0 = 5.",
    "Zu kurzer Anlauf": "Wie oben, aber OCBA startet mit nur 2 Läufen je Variante.",
    "Gestreut": "Zufällig gezogene Mittel, OCBA mit n0 = 2: derselbe kurze Anlauf in einer anderen Lage.",
    "Beste streut laut (20)": "20 Varianten, die beste streut viermal so stark wie die anderen; Sequential Halving je Runde.",
    "Beste streut leise (20)": "20 Varianten, die beste streut nur ein Viertel so stark wie die anderen; Top-Two.",
    "Lkw-Abfertigung": "15 Verteilungen von 10 Arbeitskräften, unabhängige Schichten, Knowledge Gradient.",
    "Lkw, gemeinsame Zufallszahlen": "Dieselben Verteilungen, aber jede Schicht ist für alle gleich; Sequential Halving.",
}
