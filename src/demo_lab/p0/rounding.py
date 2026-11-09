"""Rounding of P0 answers by what the number measures (rulebook §9).

Python's round() rounds halves to even (round(2.5) == 2); the rulebook rounds money
and averages of money to the dong with halves up, and percentages to 2 decimals.
Quantities are sums of base units: a fraction (2.5 kg) is part of the answer.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Union


def half_up(value: float, places: int = 0) -> Union[int, float]:
    """Money (places=0, an int) or a percentage (places=2), halves rounded up."""
    rounded = Decimal(str(float(value))).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    return int(rounded) if places == 0 else float(rounded)


def quantity(value: float) -> Union[int, float]:
    """A count or a sum of base units: whole numbers as int, a fraction kept to 2 decimals."""
    value = float(value)
    return int(round(value)) if abs(value - round(value)) < 1e-9 else half_up(value, 2)
