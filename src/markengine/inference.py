"""Value inference helpers: Form D implied post money and SAFE position value."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from markengine.config import Bucket


def sold_fraction(amount_sold: float, buckets: Sequence[Bucket]) -> float | None:
    for b in buckets:
        if b.max_amount is None or amount_sold <= b.max_amount:
            return b.sold_fraction
    return None


def infer_post_money(
    amount_sold: float | Decimal | None, buckets: Sequence[Bucket]
) -> float | None:
    """Implied post money = amount sold / typical equity sold fraction for the size bucket.
    Returns None when the amount is missing or not positive: never guess."""
    if amount_sold is None:
        return None
    amount = float(amount_sold)
    if amount <= 0:
        return None
    frac = sold_fraction(amount, buckets)
    return None if frac is None else amount / frac


def safe_position_value(invested: float, cap: float, next_pre_money: float) -> float:
    """SAFE position value: I * max(1, V / C). I invested, C the cap, V the pre money
    valuation of the next priced round."""
    if invested < 0 or cap <= 0 or next_pre_money <= 0:
        raise ValueError("invested must be >= 0, cap and next_pre_money must be > 0")
    return invested * max(1.0, next_pre_money / cap)
