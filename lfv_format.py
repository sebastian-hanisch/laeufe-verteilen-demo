"""Zahlen für die Anzeige: Dezimalkomma, Anteile in Prozent, Tausender mit Leerzeichen."""


def zahl(x: float, stellen: int = 2) -> str:
    s = f"{x:.{stellen}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s.replace(".", ",")


def vorzeichen(x: float, stellen: int = 2) -> str:
    s = zahl(x, stellen)
    return s if s.startswith("-") or float(s.replace(",", ".")) == 0 else "+" + s


def ganz(n: float) -> str:
    """Ganze Zahl mit Leerzeichen als Tausendertrenner."""
    return f"{int(round(n)):,}".replace(",", " ")


def anteil(p: float, stellen: int = 1) -> str:
    return zahl(100.0 * p, stellen) + " %"


def aufzaehlung(teile) -> str:
    teile = list(teile)
    if not teile:
        return ""
    if len(teile) == 1:
        return teile[0]
    return ", ".join(teile[:-1]) + " und " + teile[-1]
