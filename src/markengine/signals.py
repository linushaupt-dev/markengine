"""Pluggable signal interface. Only a null signal ships."""

from __future__ import annotations

from datetime import date
from typing import Protocol


class Signal(Protocol):
    """Returns a score in [-1, 1] for a company as of a date. Values outside the range are
    clamped by the engine, so a faulty plugin cannot push a mark past the cap."""

    def score(self, company_id: int, as_of: date) -> float: ...


class NullSignal:
    def score(self, company_id: int, as_of: date) -> float:
        return 0.0


def clamp_signal(value: float) -> float:
    if value != value:  # NaN is treated as no information
        return 0.0
    return max(-1.0, min(1.0, value))
