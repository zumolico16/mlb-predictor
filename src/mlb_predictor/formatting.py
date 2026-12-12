"""Numbers written the Portuguese way, for the app: decimal comma, a space
between thousands."""


def decimal(x: float, places: int) -> str:
    """`x` with a decimal comma: 0,6931."""
    return f"{x:.{places}f}".replace(".", ",")


def integer(n: int) -> str:
    """`n` with a space between thousands: 25 636."""
    return f"{n:,}".replace(",", " ")


def percent(x: float, places: int = 1) -> str:
    """The share `x` as a percentage with a decimal comma: 57,3%."""
    return f"{x:.{places}%}".replace(".", ",")
