"""PDF der Primäransicht (eine Auswahl), mit fpdf2 und den Kernschriften. Zeichen außerhalb von Latin-1 werden ersetzt."""

from fpdf import FPDF

from lfv_format import ganz, zahl

ERSATZ = {"δ": "delta", "σ": "sigma", "–": "-", "—": "-", "„": '"', "“": '"', "”": '"', "‚": "'", "‘": "'", "’": "'",
          "€": "EUR", "≤": "<=", "≥": ">=", "→": "->", "…": "...", "⌈": "ceil(", "⌉": ")", "·": "*", "−": "-", "**": ""}


def latin1(text: str) -> str:
    for alt, neu in ERSATZ.items():
        text = text.replace(alt, neu)
    return text.encode("latin-1", "replace").decode("latin-1")


def erstelle_pdf(titel: str, einstellungen: list, lauf, verdikt: str) -> bytes:
    """lauf: lfv_evaluation.Lauf (Stand am Ende)."""
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 9, latin1(titel), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for name, wert in einstellungen:
        pdf.cell(0, 6, latin1(f"{name}: {wert}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    e = lauf.ergebnis
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, latin1(f"Eine Auswahl: gewählt {lauf.namen[lauf.wahl]}, {ganz(e.n[0].sum())} Läufe"), new_x="LMARGIN", new_y="NEXT")
    breiten = (40, 30, 35, 35)
    kopf = ("Variante", "Läufe", "Mittel (Kosten)" if lauf.lkw else "Mittel", "wahre Kosten" if lauf.lkw else "wahrer Wert")
    pdf.set_font("Helvetica", "B", 9)
    for b, t in zip(breiten, kopf):
        pdf.cell(b, 6, latin1(t), border=1)
    pdf.ln()
    pdf.set_font("Helvetica", "", 9)
    mittel, wahr = lauf.anzeige(e.mittel[0]), lauf.anzeige(lauf.wahr)
    for i, name in enumerate(lauf.namen):
        marke = " (gewählt)" if i == lauf.wahl else ""
        for b, t in zip(breiten, (name + marke, ganz(e.n[0, i]), zahl(mittel[i], 3), zahl(wahr[i], 3))):
            pdf.cell(b, 5.5, latin1(t), border=1)
        pdf.ln()
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5.5, latin1(verdikt), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)
    pdf.multi_cell(0, 5.5, latin1("Für die Aufgaben dieser Demo sagt keines der Verfahren mit festem Budget eine Trefferquote zu."),
                   new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
