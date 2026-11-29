"""Backtest harness: predict each next round from earlier rounds only.

The model never sees the target value. History for a prediction is the same company's
rounds dated strictly before the target round. Models that learn anything across
companies are fitted only on rounds dated before test_start.
"""

from __future__ import annotations

import json
import math
import sqlite3
import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from typing import Protocol


@dataclass(frozen=True)
class LabeledRound:
    id: int
    company_id: int
    round_date: date
    instrument: str  # safe or priced
    amount: float
    value: float  # cap_or_pre_money
    stage: str | None
    sector: str | None


@dataclass(frozen=True)
class Target:
    """What is known when predicting. Deliberately has no value or amount field."""

    company_id: int
    round_date: date
    stage: str | None
    sector: str | None


class Model(Protocol):
    name: str

    def fit(self, train: Sequence[LabeledRound]) -> None: ...

    def predict(self, history: Sequence[LabeledRound], target: Target) -> float | None: ...


def round_value(r: LabeledRound, basis: str) -> float:
    """Value of a past round. post_money adds the raise to a priced pre money."""
    if basis == "post_money" and r.instrument == "priced":
        return r.value + r.amount
    return r.value


@dataclass
class BaselineLastRound:
    """Next round equals last round."""

    basis: str = "post_money"
    name: str = "baseline"

    def fit(self, train: Sequence[LabeledRound]) -> None:
        return None

    def predict(self, history: Sequence[LabeledRound], target: Target) -> float | None:
        if not history:
            return None
        return round_value(history[-1], self.basis)


@dataclass(frozen=True)
class MarkEstimate:
    """Optional richer output of a model: a point value, a range and a grade."""

    value: float
    low: float
    high: float
    grade: str


@dataclass(frozen=True)
class Prediction:
    company_id: int
    round_date: date
    instrument: str
    stage: str | None
    sector: str | None
    predicted: float
    actual: float
    low: float | None = None
    high: float | None = None
    grade: str | None = None

    @property
    def in_range(self) -> bool | None:
        if self.low is None or self.high is None:
            return None
        return self.low <= self.actual <= self.high

    @property
    def log_error(self) -> float:
        return abs(math.log(self.predicted / self.actual))

    @property
    def within_25pct(self) -> bool:
        return abs(self.predicted / self.actual - 1.0) <= 0.25


@dataclass(frozen=True)
class Metrics:
    n: int
    median_abs_log_error: float | None
    share_within_25pct: float | None
    coverage: float | None = None  # share of actuals inside the model's range, if it has one


def compute_metrics(preds: Sequence[Prediction]) -> Metrics:
    if not preds:
        return Metrics(0, None, None)
    ranged = [p.in_range for p in preds if p.in_range is not None]
    return Metrics(
        len(preds),
        statistics.median(p.log_error for p in preds),
        sum(p.within_25pct for p in preds) / len(preds),
        sum(ranged) / len(ranged) if ranged else None,
    )


@dataclass
class BacktestResult:
    model: str
    test_start: date | None
    predictions: list[Prediction] = field(default_factory=list)
    skipped_no_history: int = 0

    @property
    def overall(self) -> Metrics:
        return compute_metrics(self.predictions)

    def grouped(self, key: Callable[[Prediction], str | None]) -> dict[str, Metrics]:
        groups: dict[str, list[Prediction]] = defaultdict(list)
        for p in self.predictions:
            groups[key(p) or "unlabeled"].append(p)
        return {k: compute_metrics(v) for k, v in sorted(groups.items())}

    def by_stage(self) -> dict[str, Metrics]:
        return self.grouped(lambda p: p.stage)

    def by_sector(self) -> dict[str, Metrics]:
        return self.grouped(lambda p: p.sector)

    def by_instrument(self) -> dict[str, Metrics]:
        return self.grouped(lambda p: p.instrument)

    def by_grade(self) -> dict[str, Metrics]:
        return self.grouped(lambda p: p.grade)

    def to_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "test_start": self.test_start.isoformat() if self.test_start else None,
            "overall": asdict(self.overall),
            "by_stage": {k: asdict(v) for k, v in self.by_stage().items()},
            "by_sector": {k: asdict(v) for k, v in self.by_sector().items()},
            "by_instrument": {k: asdict(v) for k, v in self.by_instrument().items()},
            "skipped_no_history": self.skipped_no_history,
        }


def load_rounds(conn: sqlite3.Connection) -> list[LabeledRound]:
    rows = conn.execute("SELECT * FROM labeled_rounds ORDER BY company_id, round_date, id")
    return [
        LabeledRound(
            id=r["id"],
            company_id=r["company_id"],
            round_date=date.fromisoformat(r["round_date"]),
            instrument=r["instrument"],
            amount=float(r["amount"]),
            value=float(r["cap_or_pre_money"]),
            stage=r["stage"],
            sector=r["sector"],
        )
        for r in rows
    ]


def run_backtest(
    rounds: Sequence[LabeledRound], model: Model, test_start: date | None = None
) -> BacktestResult:
    """Walk each company's rounds in time order. The first round has no history and is
    never a target. With test_start, only targets dated on or after it are scored and the
    model is fitted on rounds dated strictly before it."""
    if test_start is not None:
        model.fit([r for r in rounds if r.round_date < test_start])
    else:
        model.fit([])
    result = BacktestResult(model=model.name, test_start=test_start)
    by_company: dict[int, list[LabeledRound]] = defaultdict(list)
    for r in sorted(rounds, key=lambda r: (r.round_date, r.id)):
        by_company[r.company_id].append(r)

    for company_rounds in by_company.values():
        if len(company_rounds) < 2:
            continue
        for actual in company_rounds:
            if test_start is not None and actual.round_date < test_start:
                continue
            history = tuple(r for r in company_rounds if r.round_date < actual.round_date)
            if not history:
                continue
            target = Target(actual.company_id, actual.round_date, actual.stage, actual.sector)
            estimate: MarkEstimate | None = None
            if hasattr(model, "predict_mark"):
                estimate = model.predict_mark(history, target)
                predicted = estimate.value if estimate else None
            else:
                predicted = model.predict(history, target)
            if predicted is None or not math.isfinite(predicted) or predicted <= 0:
                result.skipped_no_history += 1
                continue
            result.predictions.append(
                Prediction(
                    actual.company_id,
                    actual.round_date,
                    actual.instrument,
                    actual.stage,
                    actual.sector,
                    predicted,
                    actual.value,
                    estimate.low if estimate else None,
                    estimate.high if estimate else None,
                    estimate.grade if estimate else None,
                )
            )
    return result


def save_backtest(conn: sqlite3.Connection, result: BacktestResult) -> int:
    overall = result.overall
    cur = conn.execute(
        "INSERT INTO backtests (run_at, model, split_date, n_predictions, median_abs_log_error, "
        "share_within_25pct, detail_json) VALUES (?,?,?,?,?,?,?)",
        (
            datetime.now(UTC).isoformat(),
            result.model,
            result.test_start.isoformat() if result.test_start else None,
            overall.n,
            overall.median_abs_log_error,
            overall.share_within_25pct,
            json.dumps(result.to_dict()),
        ),
    )
    conn.commit()
    return int(cur.lastrowid or 0)


def format_result(result: BacktestResult) -> str:
    def row(label: str, m: Metrics) -> str:
        if m.n == 0:
            return f"  {label:<16} n=0"
        return (
            f"  {label:<16} n={m.n:<4} median abs log error={m.median_abs_log_error:.3f} "
            f"within 25%={m.share_within_25pct:.0%}"
        )

    lines = [f"model: {result.model}"]
    if result.test_start:
        lines.append(f"scored rounds dated on or after {result.test_start}")
    lines += ["overall", row("all", result.overall)]
    for title, groups in (
        ("by stage", result.by_stage()),
        ("by sector", result.by_sector()),
        ("by instrument", result.by_instrument()),
    ):
        lines.append(title)
        lines += [row(k, m) for k, m in groups.items()]
    if result.skipped_no_history:
        lines.append(f"skipped (model gave no prediction): {result.skipped_no_history}")
    return "\n".join(lines)
