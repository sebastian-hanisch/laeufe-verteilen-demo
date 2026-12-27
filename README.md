# Festes Budget: wer bekommt die nächsten Läufe? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-laeufe-verteilen-demo.streamlit.app/)**

Demo der Reihe „Die beste Variante wählen erklärt“ (Teilgebiet der Simulationsoptimierung: Auswahl aus endlich vielen Varianten) für die Website
„Sebastian Hanisch – Operations Research und Machine Learning“. Eine Simulation liefert zu jeder Variante nur verrauschte Läufe, und die Zahl der Läufe ist
vorgegeben. Die Frage: **Wer bekommt die nächsten Läufe, und was bringt das gegenüber der Gleichverteilung?** Verglichen werden **OCBA**, **Knowledge Gradient**,
**Top-Two** und **Sequential Halving** mit der Gleichverteilung, an synthetischen Aufgaben mit bekannter Wahrheit und an einer simulierten Lkw-Abfertigung, deren
erwartete Kosten exakt bekannt sind. Die Verfahren sind bekannt; eine Neuheit wird nicht behauptet.

## Warum dieses Problem

Wer unter mehreren Einstellungen eines Systems die beste sucht und sie nur simulieren kann, hat oft nur eine feste Zahl von Läufen. Gleich verteilt gehen viele davon
an Varianten, die im Zwischenstand deutlich zurückliegen. Verfahren, die nach Zwischenstand verteilen, versprechen Abhilfe. Die Frage ist, **wann** sie mehr holen, wann sie unter
die Gleichverteilung fallen und was sie zusagen.

## Kernaussage

**Bei festem Budget lag das Verteilen nach Zwischenstand meist vor der Gleichverteilung (OCBA, Knowledge Gradient und Top-Two mit einem Anlauf von 5 Läufen je Variante,
Sequential Halving je Runde ohne Anlauf): Von 45 Aufgaben lagen Knowledge Gradient (Student) und Top-Two (t) in 43 vorn und in keiner dahinter, OCBA mit eigener Varianz
in 40 vorn und in 3 dahinter, Sequential Halving je Runde in 29 vorn und in 13 dahinter.
Für die Aufgaben dieser Demo sagt keines dieser Verfahren eine Trefferquote zu, und eine feste Rangfolge ergab sich nicht.**

Gilt nur mit:

* **Aufgaben:** 42 synthetische (k = 5, 20 und 100) und drei an der Lkw-Abfertigung, alle mit **unabhängigen** Läufen.
* **Zählweise:** „Vorn“ und „dahinter“ heißen: gepaart mehr als 2 Standardfehler (SE) und bei den synthetischen Aufgaben zusätzlich mindestens 0,005 in der Trefferquote (PCS);
  an der Lkw-Abfertigung mehr als 2 SE in den erwarteten Opportunitätskosten (EOC). „Offen“ ist alles Übrige: höchstens 2 SE Unterschied, oder mehr als 2 SE, aber kleiner
  als die Schwelle. Ohne die Schwelle 0,005 liegt Top-Two mit Normal-Posterior in einer Aufgabe dahinter, Sequential Halving je Runde in 14 statt 13 und mit allen Läufen in
  5 statt 4; Knowledge Gradient (Student) liegt dann in 45 statt 43 Aufgaben vorn.
* **Fassungen:** Knowledge Gradient mit eingesetzter Varianz und Top-Two mit Normal-Posterior kamen ebenfalls auf 43 vorn und 0 dahinter. Sequential Halving mit allen Läufen: 40 vorn, 4 dahinter.
* **Zufall der Messung:** Mit einem zweiten Mess-Seed (die 37 Aufgaben ohne k = 100) blieb es bei 35 vorn und 0 dahinter für Knowledge Gradient (Student) und Top-Two (t); bei OCBA 33 statt 32 vorn
  (3 dahinter), bei Sequential Halving je Runde 10 statt 13 dahinter. Mehrere Rückstände von Sequential Halving je Runde bei k = 5 liegen knapp über der Schwelle.
* **Wer vorn liegt und wer unter die Gleichverteilung fällt,** hängt in diesen Messungen am Anlauf, am Budget und an den Streuungen (unten).
* **Gemeinsame Zufallszahlen** (ein Beispiel, die Lkw-Abfertigung, je Zweck ein eigener Strom): Mit den Standardfassungen hatte Sequential Halving je Runde bei 10 und 30 Läufen je Verteilung die kleinsten EOC;
  OCBA lag bei 10 und Top-Two bei 10 und 30 schlechter als gleich verteilt; bei 100 war kein Verfahren von gleich verteilt zu unterscheiden. Mit unabhängigen Läufen hatte Sequential Halving je Runde bei 30 und 100
  dagegen die größten EOC der vier Standardfassungen. Das sind Werte aus dem Vorrat. Frisch simuliert (nur bei 30 je Verteilung, 2 000 Auswahlen) war mit gemeinsamen
  Zufallszahlen allein Top-Two von gleich verteilt zu unterscheiden (schlechter); die kleinen Vorsprünge der anderen drei aus dem Vorrat bestätigt die frische Rechnung nicht.
* **Sequential Halving** hat eine Fehlerschranke für Werte in [0, 1] (Karnin, Koren und Somekh, in Teilen gelesen); die Normalläufe hier liegen außerhalb.

## Modell

* **Aufgabe:** k Varianten; jeder Lauf liefert einen verrauschten Wert; das Budget T zählt die **Läufe über alle Varianten summiert** („30 je Variante“ heißt T = 30·k). Gewählt wird eine Variante.
  Alle Verfahrensmodule **maximieren** Erträge; an der Lkw-Abfertigung ist der Ertrag minus die Kosten, gedreht an einer Stelle (`lfv_vehikel.ertrag`).
* **PCS** (probability of correct selection): Wahrscheinlichkeit, die beste zu wählen. **PGS(δ)** (probability of good selection): eine Variante **weniger als** δ hinter der besten.
  **EOC** (erwartete Opportunitätskosten): mittlerer wahrer Abstand der gewählten zur besten; bei zufällig gezogenen Lagen auch über die Aufgaben gemittelt.
* **Synthetische Lagen** (ein Lauf streut mit 1, sonst genannt): **beste knapp vorn** (ungünstigste Lage: eine Variante 0,5 vorn, alle anderen gleich), **Treppe** (0, −0,2, −0,4, …),
  **gestreut** (Mittel zufällig aus N(0; 0,5²)), **gestreut mit zufällig ungleichen Streuungen** (0,5 bis 2), **beste laut** (die beste streut mit 2, die anderen mit 0,5) und **beste leise** (umgekehrt), beide mit den Mitteln der ungünstigsten Lage.
  Dazu sechs schiefe Aufgaben (k = 20, 30 je Variante): rechtsschief, linksschief (Schiefe ±2) und lognormal (+6,2), jeweils auf Mittel 0 und Streuung 1 gebracht.
* **Die 45 Aufgaben:** 32 feste (k = 5 und 20 mit 10, 30, 100 je Variante und vier Lagen; k = 100 mit 10 und 30), die sechs schiefen, beste laut und leise für k = 5 und 20, drei an der Lkw-Abfertigung (10, 30, 100 je Verteilung).
* **Lkw-Abfertigung:** drei Stufen (Einfahrt, Prüfung, Laderampe) mit Plätzen 12, 8, 8; Ankünfte 18 Lkw je Stunde; je Arbeitskraft 12, 8 und 6 Bedienungen je Stunde (exponentiell); eine Stufe beginnt nur, wenn dahinter ein freier,
  nicht vergebener Platz ist; an der vollen Einfahrt wird abgewiesen; 8-Stunden-Schicht ab leerem Gate; 15 Verteilungen von 10 Arbeitskräften mit mindestens 2 je Stufe. Kosten = Lkw-Stunden + 3 × abgewiesene Lkw.
  Die erwarteten Kosten sind **exakt** (instationäre Markov-Kette): beste (3,3,4) mit 80,488, dann (2,4,4) mit +0,111 und (2,3,5) mit +3,231. Weil die zwei besten so nah liegen, ist die Kennzahl hier die EOC, daneben PGS(2).
* **Gemeinsame Zufallszahlen, je Zweck ein eigener Strom:** je Schicht ein Strom für Ankünfte, Einfahrt, Prüfung und Rampe; die k-te begonnene Bedienung einer Stufe bekommt die k-te Zahl des Stroms dieser Stufe
  (`lfv_crn.py`, Ereignissimulator). Lauf j ist dann für alle Verteilungen dieselbe Schicht.
* **Vorräte:** zwei eingefrorene Vorräte mit je 40 000 Schichten × 15 Verteilungen (`data/lfv_vorrat.npz`, 4,2 MB), unabhängig und mit gemeinsamen Zufallszahlen. **Jede Spalte ist auf die exakte Wahrheit verschoben**
  (größte Verschiebung unabhängig 0,62, entsprechend 2,5 SE des Spaltenmittels; gemeinsam 0,23, 0,9 SE); Form, Streuung und Korrelation bleiben. Gezogen wird mit Zurücklegen. Ohne Verschiebung wäre nicht sicher, welche der zwei besten im Vorrat vorn liegt (der SE eines Spaltenmittels reicht bis 0,28).
  Korrelation der Kosten zwischen den Verteilungen im gemeinsamen Vorrat: Median 0,815, von 0,628 bis 0,9995 (am höchsten zwischen (3,5,2) und (4,4,2)); die Streuung der Differenz der zwei besten sinkt von 35,2 auf 10,9.
* **Zufall:** SplitMix64 (`lfv_rng.py`) mit getrennten Strömen je Zweck, Wiederholung und Variante. Beobachtung j der Variante i in Wiederholung m ist für alle Verfahren dieselbe: Vergleiche sind **gepaart**.
  Gemessen und abgestimmt wird mit getrennten Zufalls-Seeds (20261211 und 20261212; zweiter Mess-Seed 20261213).

## Methodik

* **Gleich verteilt:** je Variante T // k Läufe, der Rest per Los.
* **OCBA** (Optimal Computing Budget Allocation; Anteile nach Hong, Fan und Luo, Verfahren 4): nach n0 Läufen je Variante geht jeder weitere Lauf an die Variante mit der größten Fehlmenge zum Sollanteil n_i ∝ S_i²/d_i²
  (d_i Abstand zur gerade Besten), n_b = S_b·√(Σ n_i²/S_i²). Fassungen: eigene Varianz je Variante oder **gepoolt** (Annahme gleicher Streuungen). Schrittweite **1** Lauf; die Regel kann auch größere Schritte und hält das Stufenbudget dann ein.
  Die zitierte Prozedur verlangt n0 ≥ 5; die Messungen mit n0 = 2 und 3 liegen außerhalb dieser Vorgabe. Die Formel stammt aus einer Näherung der PCS mit bekannten Parametern: Mit wahren Parametern erreicht sie in einer Treppe mit k = 3 (Abstände 1 und 2) das 0,954-Fache der besten Fehlerrate (Gleichverteilung 0,714); das ist eine Aussage für T → ∞.
* **Knowledge Gradient** (Frazier, Powell, Dayanik): größter erwarteter Zuwachs durch einen Lauf. Fassungen: **Student** (unbekannte Varianz, n0 ≥ 3), **eingesetzte** Stichprobenvarianz in der Formel für bekannte Varianz, **gepoolt** (nur abgestimmt).
  Die Sätze der Originalarbeit (in Teilen gelesen) gelten nur für bekannte Varianz.
* **Top-Two** (nach Russo, β = ½): Thompson-Ziehungen aus der **t-Posterior** (auch Normal-Posterior und gepoolt in den Tabellen); nach 16 erfolglosen Neuziehungen wird der Herausforderer nach einer Näherung gezogen
  (proportional zu P(Wert_J > Wert_I)). Gemessen in der Lage „beste knapp vorn“: Diese Näherung griff bei k = 10 mit 30 je Variante (4 000 Auswahlen) in 4,2 % der Herausforderer-Suchen, bei k = 20 mit 100 je Variante (1 000 Auswahlen) in 39 %. Mit bis zu 511 Neuziehungen auf denselben Läufen waren es 0,009 % und 3,8 %;
  die PCS unterschied sich um +0,1 ± 0,2 bzw. −0,1 ± 0,1 Prozentpunkte (16 gegen 511).
* **Sequential Halving** (Karnin, Koren, Somekh): ⌈log₂ k⌉ Runden, nach jeder bleibt die bessere Hälfte. **Je Runde** (Original) oder mit **allen Läufen** (Abwandlung; abgestimmt auch mit Vorlauf).
* **Standard und abgestimmt:** Standard ist OCBA mit eigener Varianz und n0 = 5, KG Student und Top-Two t mit n0 = 5, Sequential Halving je Runde. „Abgestimmt“ wählt je Verfahren eine Fassung aus einem Raster
  (n0 aus 2, 3, 5, 10, 20, bei 10 je Variante aus 2, 3, 5, 7; alle Varianzfassungen; Halving je Runde, alle Läufe, Vorlauf 2, 3, 5, 10) **auf dem Abstimm-Seed** (4 000 bzw. 2 000 Auswahlen; synthetisch nach PCS, Lkw nach EOC) und misst sie auf dem Mess-Seed.
  Das ist für zwölf Zellen gemacht (Streuungen und Lkw-Abfertigung).
* **Wiederholungen:** 10 000 Auswahlen je Zelle; k = 20 mit 100 je Variante und Lkw mit 100 je Verteilung 4 000; k = 100 nur 1 000 (SE bis 1,6 Punkte).

## Befunde (gemessen, keine Behauptungen)

Zahlen aus den eingefrorenen Tabellen (`data/lfv_tabellen.json`, Erzeuger `tools/lfv_make_tables.py` mit `--check`); `tests/test_claims.py` prüft jede Tabelle gegen diese Daten.
Die Live-Werte der App (200 Auswahlen mit dem Zufalls-Seed der Seitenleiste) weichen davon ab.

### Zählung über die 45 Aufgaben

| Feste Fassung | vorn | dahinter | offen | davon mehr als 2 SE, unter 0,005 (davor / dahinter) | vorn / dahinter ohne die Schwelle 0,005 |
|---|---|---|---|---|---|
| OCBA (eigene Varianz, n0 = 5) | 40 | 3 | 2 | 0 / 0 | 40 / 3 |
| Knowledge Gradient (Student, n0 = 5) | 43 | 0 | 2 | 2 / 0 | 45 / 0 |
| Knowledge Gradient (eingesetzte Varianz, n0 = 5) | 43 | 0 | 2 | 1 / 0 | 44 / 0 |
| Top-Two (t-Posterior, n0 = 5) | 43 | 0 | 2 | 1 / 0 | 44 / 0 |
| Top-Two (Normal-Posterior, n0 = 5) | 43 | 0 | 2 | 0 / 1 | 43 / 1 |
| Sequential Halving (je Runde) | 29 | 13 | 3 | 0 / 1 | 29 / 14 |
| Sequential Halving (alle Läufe) | 40 | 4 | 1 | 0 / 1 | 40 / 5 |

OCBA liegt bei „beste knapp vorn“ mit 100 je Variante (k = 5 und 20) und bei „beste laut“ mit k = 20 und 30 je Variante dahinter. Von den 13 Rückständen von Sequential Halving je Runde sind 10 bei k = 5.

Gegenprobe mit zweitem Mess-Seed über die 37 Aufgaben ohne k = 100:

| Feste Fassung | erster Mess-Seed: vorn / dahinter / offen | zweiter Mess-Seed: vorn / dahinter / offen |
|---|---|---|
| OCBA (eigene Varianz, n0 = 5) | 32 / 3 / 2 | 33 / 3 / 1 |
| Knowledge Gradient (Student, n0 = 5) | 35 / 0 / 2 | 35 / 0 / 2 |
| Top-Two (t-Posterior, n0 = 5) | 35 / 0 / 2 | 35 / 0 / 2 |
| Sequential Halving (je Runde) | 21 / 13 / 3 | 21 / 10 / 6 |

### Der Anlauf

k = 10, beste knapp vorn, 30 je Variante, PCS; gleich verteilt 0,860 (exakt 0,859):

| n0 | 2 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| OCBA, eigene Varianz | 0,767 | 0,845 | 0,893 | 0,935 | 0,949 |
| OCBA, gepoolte Varianz | 0,850 | 0,878 | 0,908 | 0,940 | 0,951 |
| KG, Student | nicht definiert | 0,958 | 0,958 | 0,958 | 0,953 |
| KG, eingesetzte Varianz | 0,874 | 0,945 | 0,960 | 0,964 | 0,955 |
| Top-Two, t-Posterior | 0,945 | 0,948 | 0,951 | 0,952 | 0,940 |
| Sequential Halving, Vorlauf n0, alle Läufe | 0,896 | 0,893 | 0,911 | 0,932 | 0,933 |

Unter gleich verteilt lagen in dieser Lage nur OCBA mit eigener Varianz (n0 = 2 und 3) und mit gepoolter Varianz (n0 = 2); Sequential Halving je Runde (ohne n0) lag mit 0,846 ebenfalls darunter. n0 = 20 heißt: zwei Drittel des Budgets sind gleich verteilt;
0,949 ist der größte gemessene Wert von OCBA mit eigener Varianz, mit gepoolter Varianz sind es 0,951; beide liegen am Rand des Rasters. Gestreut, ebenfalls 30 je Variante (gleich verteilt 0,723), lag OCBA mit eigener Varianz für jedes n0 darüber:

| n0 | 2 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| OCBA, eigene Varianz | 0,735 | 0,785 | 0,801 | 0,807 | 0,788 |
| OCBA, gepoolte Varianz | 0,804 | 0,808 | 0,815 | 0,815 | 0,792 |
| KG, Student | nicht definiert | 0,801 | 0,801 | 0,801 | 0,787 |
| KG, eingesetzte Varianz | 0,780 | 0,813 | 0,817 | 0,815 | 0,794 |
| Top-Two, t-Posterior | 0,805 | 0,810 | 0,808 | 0,806 | 0,784 |
| Sequential Halving, Vorlauf n0, alle Läufe | 0,797 | 0,799 | 0,799 | 0,794 | 0,770 |

Über die 32 festen Aufgaben, **Zahl der Aufgaben hinter gleich verteilt** (Schwelle wie oben):

| Fassung | n0 = 2 | n0 = 3 | n0 = 5 |
|---|---|---|---|
| OCBA (eigene Varianz) | 12 | 3 | 2 |
| OCBA (gepoolte Varianz) | 3 | nicht gemessen | nicht gemessen |
| Knowledge Gradient (eingesetzte Varianz) | 4 | 0 | 0 |
| Knowledge Gradient (Student) | nicht definiert | 0 | 0 |
| Top-Two (Normal-Posterior) | 2 | 2 | 0 |
| Top-Two (t-Posterior) | nicht gemessen | 0 | 0 |

Gepoolte Varianz senkte die Rückstände von OCBA bei n0 = 2 von 12 auf 3: Der Befund hängt an der Umsetzung. Dabei ist die Annahme gleicher Streuungen in 8 der 32 Aufgaben falsch,
und n0 = 2 liegt unter dem n0 ≥ 5, das die zitierte OCBA-Prozedur verlangt. Knowledge Gradient mit eingesetzter Varianz kann bei kurzem Anlauf weit fallen
(k = 100, beste knapp vorn, 30 je Variante: 0,521 / 0,918 / 0,968 bei n0 = 2 / 3 / 5; gleich verteilt 0,581). Die Student-Fassung hat ihren Preis an anderer Stelle: k = 100, Treppe, 10 je Variante 0,856 gegen 0,975 (eingesetzt).
Eine Rechnung zum Mechanismus: Bei 8,0 % aller Anläufe aus zwei Läufen liegt die geschätzte Streuung unter einem Zehntel der wahren (mindestens eine von 10 Varianten: 56 %), mit fünf Läufen 0,02 %. Bei einer so unterschätzten
Variante sinkt in der OCBA-Formel das Gewicht S²/d² auf ein Hundertstel (der Sollanteil ist dieses Gewicht geteilt durch die Summe aller Gewichte). Dass das die Kurven erklärt, ist eine Deutung.

### Hilft mehr Budget jedem gleich?

k = 10, beste knapp vorn, PCS:

| Läufe je Variante | 10 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|
| gleich verteilt | 0,537 | 0,744 | 0,860 | 0,961 | 0,998 |
| OCBA (eigene Varianz, n0 = 5) | 0,675 | 0,847 | 0,893 | 0,924 | 0,942 |
| OCBA (eigene Varianz, n0 = 2) | 0,575 | 0,716 | 0,767 | 0,809 | 0,841 |
| Knowledge Gradient (Student, n0 = 5) | 0,652 | 0,876 | 0,958 | 0,996 | 1,000 |
| Knowledge Gradient (eingesetzte Varianz, n0 = 2) | 0,592 | 0,789 | 0,874 | 0,932 | 0,965 |
| Top-Two (t-Posterior, n0 = 5) | 0,635 | 0,871 | 0,951 | 0,991 | 0,999 |
| Top-Two (t-Posterior, n0 = 2) | 0,646 | 0,865 | 0,945 | 0,988 | 0,998 |
| Sequential Halving (je Runde) | 0,570 | 0,763 | 0,846 | 0,935 | 0,988 |

OCBA mit n0 = 5 liegt bis 30 je Variante über gleich verteilt und ab 50 darunter; mit n0 = 2 liegt es nur bei 10 darüber. Bei 100 je Variante und k = 5 bzw. 20 wählte das Abstimmen n0 = 50 (die Hälfte des Budgets im Anlauf; bei Gleichstand das kleinere n0):
gemessen 1,000 gegen 0,999 bzw. 1,000 gegen 0,996, beide knapp darüber: mehr als 2 SE, aber weniger als die Schwelle 0,005, nahe an der Obergrenze 1 (n0 = 5: 0,967 bzw. 0,915, darunter). Für die Kurve mit k = 10 ist kein abgestimmtes n0 gemessen.
Literatur: Wu und Zhou (2018, Satz 3.1) zeigen für OCBA und zwei Abwandlungen mit festem n0 (unabhängige Normalläufe), dass die Fehlwahlquote nur langsamer als exponentiell fällt, für beliebig viele Varianten mit paarweise verschiedenen Mitteln. Die Lage „beste knapp vorn“ (alle anderen gleich) erfüllt diese Voraussetzung nicht, und die hier gerechnete Zuteilung ist nicht genau eine der drei Fassungen. Ob der Satz die Kurve erklärt, ist eine Deutung.

Gestreut, PCS:

| Läufe je Variante | 10 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|
| gleich verteilt | 0,568 | 0,663 | 0,723 | 0,775 | 0,834 |
| OCBA (eigene Varianz, n0 = 5) | 0,657 | 0,761 | 0,801 | 0,846 | 0,893 |
| OCBA (eigene Varianz, n0 = 2) | 0,603 | 0,687 | 0,735 | 0,783 | 0,835 |
| Knowledge Gradient (Student, n0 = 5) | 0,648 | 0,754 | 0,801 | 0,845 | 0,891 |
| Knowledge Gradient (eingesetzte Varianz, n0 = 2) | 0,625 | 0,730 | 0,780 | 0,834 | 0,890 |
| Top-Two (t-Posterior, n0 = 5) | 0,647 | 0,765 | 0,808 | 0,855 | 0,908 |
| Top-Two (t-Posterior, n0 = 2) | 0,651 | 0,763 | 0,805 | 0,855 | 0,906 |
| Sequential Halving (je Runde) | 0,599 | 0,698 | 0,746 | 0,802 | 0,855 |

Gestreut bleibt OCBA mit n0 = 5 auf allen fünf Budgets vor der Gleichverteilung; die gemessenen Werte von Top-Two (n0 = 5) liegen bei 30, 50 und 100 höher. Mit n0 = 2 schrumpft der Vorsprung von OCBA mit dem Budget; bei 50 und 100 ist er nicht mehr von null zu unterscheiden (höchstens 2 SE).

### Wer vorn liegt, hängt an den Streuungen

PCS, Standard / abgestimmt; * = abgestimmte Fassung mit gepoolter Varianz, deren Annahme in dieser Aufgabe falsch ist:

| Aufgabe (30 je Variante) | gleich verteilt | OCBA | KG | Top-Two | Sequential Halving |
|---|---|---|---|---|---|
| k = 5, gleiche Streuungen | 0,921 | 0,926 / 0,956 | 0,963 / 0,963 | 0,952 / 0,957 | 0,895 / 0,947 |
| k = 5, beste laut | 0,868 | 0,866 / 0,892 | 0,911 / 0,911 | 0,890 / 0,890 | 0,626 / 0,799 |
| k = 5, beste leise | 0,691 | 0,885 / 0,911 * | 0,877 / 0,894 | 0,846 / 0,858 * | 0,822 / 0,837 |
| k = 20, gleiche Streuungen | 0,786 | 0,865 / 0,946 | 0,954 / 0,968 | 0,950 / 0,958 | 0,824 / 0,922 |
| k = 20, beste laut | 0,818 | 0,770 / 0,852 | 0,926 / 0,933 | 0,946 / 0,946 | 0,491 / 0,744 |
| k = 20, beste leise | 0,209 | 0,883 / 0,947 * | 0,744 / 0,855 * | 0,674 / 0,791 * | 0,874 / 0,874 |

Zwischen der besten und der schwächsten adaptiven Fassung liegen in den vier Zellen mit ungleichen Streuungen 0,064 bis 0,454 (Standard) bzw. 0,074 bis 0,202 (abgestimmt). Unter gleich verteilt liegen mit der Standardfassung:
Sequential Halving je Runde bei k = 5 (gleiche Streuungen und beste laut) und bei k = 20 (beste laut), OCBA bei k = 20 (beste laut). Bei „beste leise“ lag keine Standardfassung darunter.
Führend unter den abgestimmten Fassungen (mehr als 2 SE vor der zweiten): Knowledge Gradient bei k = 5 (gleiche Streuungen und beste laut) und k = 20 (gleiche Streuungen, gepoolt), Top-Two bei k = 20 (beste laut), OCBA mit gepoolter Varianz bei „beste leise“ (k = 5 und 20; Annahme dort falsch).

### Lkw-Abfertigung, unabhängige Läufe

EOC (kleiner ist besser), Standard / abgestimmt; * = gepoolte Varianz (die Annahme gleicher Streuungen gilt hier nicht); „(schlechter)“ und „(offen)“ gegen gleich verteilt; „(offen)“ heißt hier: höchstens 2 SE Unterschied:

| Läufe je Verteilung | gleich verteilt | OCBA | KG | Top-Two | Sequential Halving |
|---|---|---|---|---|---|
| 10 | 0,941 | 0,692 / 0,506 * | 0,669 / 0,497 * | 0,603 / 0,514 * | 0,645 / 0,553 |
| 30 | 0,573 | 0,232 / 0,222 * | 0,337 / 0,222 * | 0,256 / 0,222 * | 0,426 / 0,307 |
| 100 | 0,291 | 0,065 / 0,059 | 0,092 / 0,063 * | 0,065 / 0,063 * | 0,177 / 0,101 |

Alle vier lagen mit Standard und abgestimmt bei jedem Budget vor der Gleichverteilung. Unter den abgestimmten hatte Sequential Halving bei jedem Budget die größten EOC.
Die PCS liegt dort bei den Fassungen der Tabelle zwischen 0,40 und 0,53. Die zwei besten liegen nur 0,111 auseinander, bei Streuungen der Schichtkosten von 23 bis 57 je Verteilung; darauf wird die niedrige PCS zurückgeführt (Deutung).

### Lkw-Abfertigung, gemeinsame Zufallszahlen (je Zweck ein eigener Strom)

| Läufe je Verteilung | gleich verteilt | OCBA | KG | Top-Two | Sequential Halving |
|---|---|---|---|---|---|
| 10 | 0,222 | 0,261 (schlechter) / 0,122 * | 0,165 / 0,100 * | 0,284 (schlechter) / 0,182 * | 0,095 / 0,067 |
| 30 | 0,074 | 0,064 / 0,067 (offen) * | 0,058 / 0,058 | 0,096 (schlechter) / 0,081 (offen) * | 0,055 / 0,050 |
| 100 | 0,050 | 0,048 (offen) / 0,055 (offen) * | 0,051 (offen) / 0,047 (offen) * | 0,051 (offen) / 0,052 (offen) | 0,049 (offen) / 0,047 |

OCBA, Knowledge Gradient und Top-Two rechnen die Verteilungen dabei als unabhängig, also **außerhalb ihrer Voraussetzung**; Verfahren für korrelierte Läufe sind nicht gebaut. Bei 10 und 30 hatte Sequential Halving die kleinsten EOC, mit den Standardfassungen (je Runde)
wie abgestimmt (alle Läufe, bei 30 mit Vorlauf 3). Bei 100 liegen alle nahe beieinander (EOC 0,047 bis 0,055) und die Verdikte nennen mehrere gleichauf.

### Frisch simulierte Gegenprobe

30 Läufe je Verteilung, 2 000 Auswahlen, jede Schicht neu simuliert (Ereignissimulator, nichts verschoben), EOC ± SE:

| Verfahren | unabhängig: frisch / Vorrat | gemeinsam: frisch / Vorrat |
|---|---|---|
| gleich verteilt | 0,597 ± 0,033 / 0,573 ± 0,012 | 0,061 ± 0,004 / 0,074 ± 0,003 |
| OCBA (eigene Varianz, n0 = 5) | 0,228 ± 0,016 / 0,232 ± 0,007 | 0,068 ± 0,005 / 0,064 ± 0,002 |
| Knowledge Gradient (Student, n0 = 5) | 0,332 ± 0,020 / 0,337 ± 0,009 | 0,058 ± 0,003 / 0,058 ± 0,001 |
| Top-Two (t-Posterior, n0 = 5) | 0,247 ± 0,017 / 0,256 ± 0,008 | 0,098 ± 0,009 / 0,096 ± 0,004 |
| Sequential Halving (je Runde) | 0,403 ± 0,022 / 0,426 ± 0,010 | 0,055 ± 0,002 / 0,055 ± 0,001 |

Gepaart gegen gleich verteilt, frisch, Differenz der EOC ± SE (negativ heißt besser als gleich verteilt):

| Verfahren | unabhängig | gemeinsam |
|---|---|---|
| OCBA (eigene Varianz, n0 = 5) | −0,3685 ± 0,0348 | +0,0067 ± 0,0068 |
| Knowledge Gradient (Student, n0 = 5) | −0,2643 ± 0,0339 | −0,0032 ± 0,0049 |
| Top-Two (t-Posterior, n0 = 5) | −0,3496 ± 0,0353 | +0,0368 ± 0,0097 |
| Sequential Halving (je Runde) | −0,1939 ± 0,0392 | −0,0069 ± 0,0048 |

Mit unabhängigen Läufen liegen frisch alle vier mehr als 2 SE vor gleich verteilt. Mit gemeinsamen Zufallszahlen ist nur Top-Two mehr als 2 SE von gleich verteilt entfernt (schlechter);
die kleinen Unterschiede der anderen drei sind frisch nicht von null zu unterscheiden, bei OCBA mit anderem Vorzeichen als im Vorrat.

Neun der zehn Zellen liegen höchstens 1 kombinierten SE auseinander. Die zehnte, gleich verteilt mit gemeinsamen Zufallszahlen, liegt 2,4 SE auseinander.
Eine zweite frische Rechnung dieser Zelle mit anderem Zufalls-Seed und 4 000 Auswahlen ergab 0,074 ± 0,004 (Vorrat 0,074); der erste Abstand wird deshalb als Zufall der Stichprobe gewertet.

## Befunde und Korrekturen gegenüber früheren Rechnungen

Frühere eigene Rechnungen mit anderen Zufallsgeneratoren dienten als Erwartung; hier ist alles mit SplitMix64 und den Verfahren dieses Repos neu gemessen. Die früheren Rechnungen liegen nicht im Repo; die früheren Werte sind hier nicht nachprüfbar. Wo sich Zahlen unterscheiden, gilt die neue:

* **45 statt 48 Aufgaben:** Eine frühere Zählung nannte 48 Aufgaben. Drei davon (k = 20, 30 je Variante, „beste knapp vorn“, „gestreut“ und „gestreut mit ungleichen Streuungen“) standen zweimal darin; gezählt werden hier die 45 verschiedenen.
* **Sequential Halving je Runde** liegt häufiger dahinter als früher (13 von 45, mit zweitem Seed 10 von 37; früher 8 von 48). Die zusätzlichen Fälle sind meist kleine Rückstände bei k = 5. Eine unabhängige Rechnung über Rundenmittel mit anderem Zufallsgenerator bestätigt das Vorzeichen
  in drei dieser Aufgaben mit k = 5 (beste knapp vorn mit 30, Treppe mit 30 und 100 je Variante; `tests/test_oracle_budget.py`).
* **Gleiche Streuungen, k = 5:** Früher hieß es, bei gleichen Streuungen liege keine Standardfassung unter gleich verteilt. Gemessen liegt Sequential Halving je Runde bei k = 5 darunter (0,895 gegen 0,921).
* **Gestreut, n0 = 2:** Bei 100 je Variante ist OCBA gepaart nicht von gleich verteilt zu unterscheiden (höchstens 2 SE) (früher aus ungepaarten Werten „knapp darunter“).
* **Gemeinsame Zufallszahlen** waren früher mit einer Synchronisierung je Lkw gemessen, jetzt je Zweck. Das Bild (Sequential Halving vorn bei 10 und 30, OCBA bei 10 und Top-Two bei 10 und 30 schlechter als gleich verteilt) blieb.
  Anders als früher liegt OCBA (Standard) bei 30 aus dem Vorrat vor gleich verteilt (früher offen; frisch simuliert nicht bestätigt), Top-Two abgestimmt bei 10 vor gleich verteilt (früher offen) und bei 30 höchstens 2 SE davon entfernt (früher schlechter).
* **Abgestimmte Fassungen** werden durchweg auf dem Abstimm-Seed gewählt, nicht nach der Messung. Eine Mindestzahl je Variante gehört nicht mehr zum Raster.
* **Wiederholungen bei k = 100:** 1 000 je Zelle.

## Ehrliche Grenzen

* **Keine Zusage.** Alle Aussagen sind Messungen an diesen Aufgaben. Es gibt keine Rangfolge der Verfahren, die über sie hinaus belegt ist.
* Die Zählungen hängen an der Wahl der 45 Aufgaben (viele mit kleinem k und der ungünstigsten Lage) und an der Schwelle.
* „Beste laut“ und „beste leise“ nur bei k = 5 und 20 und einem Verhältnis der Streuungen (4); zufällig ungleiche Streuungen zwischen 0,5 und 2 auch bei k = 100. Schiefe Läufe nur bei k = 20 mit 30 je Variante und an der Lkw-Abfertigung.
* Gemeinsame Zufallszahlen an **einem** Beispiel; die frische Gegenprobe nur bei 30 je Verteilung mit 2 000 Auswahlen.
* Die Tabellen zur Lkw-Abfertigung kommen aus **verschobenen** Vorräten mit Zurücklegen.
* Die gepoolten abgestimmten Fassungen nutzen in mehreren Aufgaben eine falsche Annahme; wer sie zeigt, muss das dazusagen.
* Top-Two nutzt nach 16 erfolglosen Neuziehungen eine Näherung (Anteil und Wirkung oben); β = ½ ist nicht abgestimmt.
* OCBA mit Schrittweite 1; das stufenweise Verfahren der Quelle mit größeren Stufen ist nicht gemessen.
* Die Originalarbeit zu OCBA (Chen u. a. 2000) ist nicht gelesen; die Formeln folgen Hong, Fan und Luo. Die Quellen zu Knowledge Gradient, Top-Two und Sequential Halving sind nur in Teilen eingesehen (Regeln und Voraussetzungen), die zu Wu und Zhou ebenfalls.

## Bewusst nicht umgesetzt

* Der Rahmen mit **fester Sicherheit** (etwa Track-and-Stop nach Garivier und Kaufmann), die Verfahren mit Wert der Information nach Chick und Inoue, Expected Improvement, Successive Rejects.
* Zuteilregeln für **korrelierte** Läufe (etwa OCBA nach Fu u. a. 2007).
* Eine Mindestzahl je Variante während des Verteilens und eine Abstimmung von β.
* Mehr als 100 Varianten (dort wächst das Budget sinnvollerweise mit k); falsche Eingabemodelle; Nebenbedingungen.

## Verifikation

* **Kern:** je Einheit ein Mini-Test, großenteils von Hand (`tests/test_kern.py`), darunter OCBA-Anteile, KG-Werte, Halbierungspläne und die Gleichstandsregeln.
* **Orakel gegen die Definition** (`tests/test_oracle_budget.py`): gleich verteilt gegen scipy-Quadratur und Nachspielen; OCBA, Knowledge Gradient und Sequential Halving gegen naive Schleifen auf denselben Beobachtungen; die OCBA-Zuteilung für beliebige Schrittweiten gegen eine Schleife;
  KG-Werte gegen den numerisch integrierten Zuwachs, Ψ gegen die t-Verteilung aus scipy; Top-Two-Anteile gegen Russos Formel mit numerisch integrierten Wahrscheinlichkeiten; Sequential Halving je Runde gegen eine Rechnung über Rundenmittel.
* **Lkw-Abfertigung** (`tests/test_oracle_crn.py`): der Ereignissimulator mit gemeinsamen Zufallszahlen gegen eine Fassung mit einzelnen Lkw auf denselben Strömen; Ankünfte und k-te Dauern bitgleich über alle Verteilungen; ein Beispiel mit drei Lkw von Hand;
  die exakte Wahrheit gegen Matrixexponential.
* **Zweig-Tests** (`tests/test_zweige.py`), **Verdikte** an den Schwellen (`tests/test_verdicts.py`), **Daten** (`tests/test_daten.py`), **Zahlen dieser README** (`tests/test_claims.py`).
* **Oberfläche:** AppTest über Presets, Lagen, Verfahren und Reglerränder (`tests/test_app_presets.py`, `tests/test_app.py`), Layout, Permalink, ausgeblendete Regler, Footer, Laufzeit-Importe, Nachladen geänderter Module.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `lfv_ocba.py` | OCBA: Anteile, Zuteilung für beliebige Schrittweite, Lauf |
| `lfv_halving.py` | Sequential Halving: Rundenplan, Runde, Lauf |
| `lfv_regeln.py` | Gleich verteilt, Knowledge Gradient, Top-Two |
| `lfv_core.py` | Verfahrensschlüssel, Kennzahlen, exakte PCS der Gleichverteilung |
| `lfv_los.py` | Zufall der Verfahren (Gleichstände, Rest, Posterior-Ziehungen) |
| `lfv_aufgaben.py` | Synthetische Lagen und Rauschformen |
| `lfv_rng.py`, `lfv_quellen.py`, `lfv_vehikel.py` | Kopien aus `auswahlzusage-demo`: SplitMix64, Beobachtungsquellen, Lkw-Abfertigung (unabhängig, exakte Wahrheit) |
| `lfv_crn.py` | Lkw-Abfertigung mit gemeinsamen Zufallszahlen, je Zweck ein Strom |
| `lfv_vorrat.py`, `lfv_frisch.py` | Vorräte laden; frisch simulierte Läufe |
| `lfv_messung.py`, `lfv_zellen.py` | Eine Zelle messen; welche Zellen gemessen werden |
| `lfv_evaluation.py` | Rechnungen der App, Verdikte als reine Funktionen |
| `lfv_visualization.py`, `lfv_pdf_export.py`, `lfv_format.py`, `lfv_layout.py`, `lfv_presets.py`, `lfv_constants.py` | Diagramme, PDF, Zahlenformat, fester Kopf, Presets und Permalink, Konstanten |
| `modul_frisch.py` | Geänderte Hilfsmodule nach einem Update neu laden |
| `data/lfv_vorrat.npz`, `data/lfv_tabellen.json` | Vorräte und vorgerechnete Messungen |
| `tools/lfv_make_pool.py`, `tools/lfv_make_tables.py` | Erzeuger mit `--check` |
| `tools/lfv_readme_tabellen.py` | Gibt die Zahlentabellen dieser README aus den Daten aus |
| `tests/` | Tests |

`tools/lfv_make_pool.py` braucht rund 3 bis 4 Minuten. `tools/lfv_make_tables.py` rechnet in Teilen (mehrfach mit `--sekunden`, dann `--zweitseed`, `--frisch 0` bis `--frisch 3`, `--rueckfall`, `--zusammen`); die Zellen brauchten auf einem Kern eines belasteten Rechners
zusammen rund zwei Stunden Rechenzeit. `--check` prüft Form, Prüfsumme und eine neu gerechnete Teilmenge.

## Lokal ausführen

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

In der Streamlit Community Cloud wird die App mit Python 3.14 angelegt.

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Die Suite hat 540 Tests und dauert wenige Minuten.

Gebaut mit Streamlit, Plotly, NumPy, SciPy, pandas und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
