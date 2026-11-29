"""The mark engine: V_t = V0 * (I_t / I_0) * (1 + a * s_t), with a range and a grade.

Each lever is behind a flag in config: drift_index, range_widening, signal. With every
lever off the point estimate equals the baseline (the last round value).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from markengine.backtest import LabeledRound, MarkEstimate, Target, round_value
from markengine.config import Config, EngineConfig, Levers
from markengine.signals import NullSignal, Signal, clamp_signal

DAYS_PER_MONTH = 30.4375
DAYS_PER_YEAR = 365.25
GRADES = "ABCD"
QUALITIES = ("disclosed", "inferred", "unknown")


class CompanyStatus(StrEnum):
    ACTIVE = "active"
    SHUTDOWN = "shutdown"
    ACQUIRED = "acquired"


@dataclass(frozen=True)
class MarkResult:
    value: float
    low: float
    high: float
    grade: str
    quality: str
    months_since_round: float
    v0: float
    drift_factor: float
    signal_factor: float
    override: str | None
    model_version: str

    def as_inputs(self) -> dict[str, object]:
        return {
            "v0": self.v0,
            "months_since_round": round(self.months_since_round, 3),
            "drift_factor": self.drift_factor,
            "signal_factor": self.signal_factor,
            "quality": self.quality,
            "override": self.override,
        }


def grade_for(quality: str, months: float, cfg: EngineConfig) -> str:
    """A to D from data quality and age. Quality sets the starting notch and each age
    threshold exceeded adds one."""
    if quality not in QUALITIES:
        raise ValueError(f"quality must be one of {QUALITIES}, got {quality!r}")
    idx = cfg.quality_offset[quality] + sum(months > t for t in cfg.grade_age_months)
    return GRADES[min(len(GRADES) - 1, idx)]


@dataclass
class _Sums:
    r: float = 0.0
    t: float = 0.0
    n: int = 0


class Engine:
    def __init__(
        self,
        config: Config,
        levers: Levers | None = None,
        signal: Signal | None = None,
    ) -> None:
        self.config = config
        self.cfg = config.engine
        self.levers = levers if levers is not None else config.engine.levers
        self.signal: Signal = signal or NullSignal()
        self._g_global = 0.0
        self._g_stage: dict[str, float] = {}
        self._g_stage_sector: dict[tuple[str, str], float] = {}
        self._n_pairs = 0
        self._stats_stage: dict[str, tuple[int, float]] = {}
        self._stats_stage_sector: dict[tuple[str, str], tuple[int, float]] = {}

    # ------------------------------------------------------------ naming
    @property
    def model_version(self) -> str:
        on = [n for n, v in vars(self.levers).items() if v]
        return "engine-v1" + ("+" + "+".join(on) if on else "")

    @property
    def name(self) -> str:
        return self.model_version

    # --------------------------------------------------------------- fit
    def fit(self, train: Sequence[LabeledRound]) -> None:
        """Estimate the drift index from consecutive round pairs in the training rounds.
        log(next value / last round value) is regressed on elapsed years with a rate
        shrunk global to stage to stage and sector. Only the data passed in is used."""
        basis = self.config.baseline_value_basis
        by_company: dict[int, list[LabeledRound]] = defaultdict(list)
        for r in sorted(train, key=lambda r: (r.round_date, r.id)):
            by_company[r.company_id].append(r)
        total = _Sums()
        stage: dict[str, _Sums] = defaultdict(_Sums)
        stage_sector: dict[tuple[str, str], _Sums] = defaultdict(_Sums)
        for rounds in by_company.values():
            for prev, nxt in zip(rounds, rounds[1:], strict=False):
                dt = (nxt.round_date - prev.round_date).days / DAYS_PER_YEAR
                if dt <= 0:
                    continue
                r = math.log(nxt.value / round_value(prev, basis))
                total.r += r
                total.t += dt
                total.n += 1
                if prev.stage:
                    stage[prev.stage].r += r
                    stage[prev.stage].t += dt
                    stage[prev.stage].n += 1
                    if prev.sector:
                        key = (prev.stage, prev.sector)
                        stage_sector[key].r += r
                        stage_sector[key].t += dt
                        stage_sector[key].n += 1
        self._n_pairs = total.n
        self._stats_stage = {s: (v.n, v.t) for s, v in stage.items()}
        self._stats_stage_sector = {key: (v.n, v.t) for key, v in stage_sector.items()}
        k = self.cfg.drift_shrink_years
        self._g_global = total.r / total.t if total.t > 0 else 0.0
        self._g_stage = {s: (v.r + k * self._g_global) / (v.t + k) for s, v in stage.items()}
        self._g_stage_sector = {
            key: (v.r + k * self._g_stage[key[0]]) / (v.t + k) for key, v in stage_sector.items()
        }

    def drift_rate(self, stage: str | None, sector: str | None) -> float:
        """Annual log drift for the group of the last round. Falls back up the hierarchy."""
        if stage and sector and (stage, sector) in self._g_stage_sector:
            return self._g_stage_sector[(stage, sector)]
        if stage and stage in self._g_stage:
            return self._g_stage[stage]
        return self._g_global

    @property
    def n_pairs(self) -> int:
        """Round pairs the drift index was fitted on."""
        return self._n_pairs

    def group_stats(self, stage: str, sector: str) -> tuple[int, float]:
        """(pairs, exposure years) for exactly this stage and sector group."""
        return self._stats_stage_sector.get((stage, sector), (0, 0.0))

    def stage_stats(self, stage: str) -> tuple[int, float]:
        return self._stats_stage.get(stage, (0, 0.0))

    # -------------------------------------------------------------- mark
    def mark_value(
        self,
        v0: float,
        last_round_date: date,
        as_of: date,
        stage: str | None,
        sector: str | None,
        quality: str = "disclosed",
        company_id: int | None = None,
        status: CompanyStatus = CompanyStatus.ACTIVE,
        acquisition_price: float | None = None,
    ) -> MarkResult:
        """Mark from the last round value. A shutdown or acquisition overrides the model."""
        if v0 <= 0 and status is not CompanyStatus.SHUTDOWN:
            raise ValueError("v0 must be positive")
        if as_of < last_round_date:
            raise ValueError("as_of is before the last round")
        months = (as_of - last_round_date).days / DAYS_PER_MONTH
        grade = grade_for(quality, months, self.cfg)
        version = self.model_version

        if status is CompanyStatus.SHUTDOWN:
            return MarkResult(
                0.0, 0.0, 0.0, grade, quality, months, v0, 1.0, 1.0, "shutdown", version
            )
        if status is CompanyStatus.ACQUIRED:
            if acquisition_price is None or acquisition_price <= 0:
                raise ValueError("an acquired company needs a positive acquisition_price")
            p = acquisition_price
            return MarkResult(p, p, p, grade, quality, months, v0, 1.0, 1.0, "acquisition", version)

        years = months * DAYS_PER_MONTH / DAYS_PER_YEAR
        drift = math.exp(self.drift_rate(stage, sector) * years) if self.levers.drift_index else 1.0
        sig = 1.0
        if self.levers.signal and company_id is not None:
            sig = 1.0 + self.cfg.signal_cap * clamp_signal(self.signal.score(company_id, as_of))
        value = v0 * drift * sig

        sigma = self.cfg.sigma_by_stage.get(stage or "", self.cfg.sigma_default)
        width_months = max(months, self.cfg.min_months) if self.levers.range_widening else 12.0
        half = self.cfg.z * sigma * math.sqrt(width_months / 12.0)
        return MarkResult(
            value, value * math.exp(-half), value * math.exp(half),
            grade, quality, months, v0, drift, sig, None, version,
        )  # fmt: skip

    # ------------------------------------------------- backtest interface
    def predict_mark(self, history: Sequence[LabeledRound], target: Target) -> MarkEstimate | None:
        if not history:
            return None
        last = history[-1]
        res = self.mark_value(
            round_value(last, self.config.baseline_value_basis),
            last.round_date,
            target.round_date,
            last.stage,
            last.sector or target.sector,
            quality="disclosed",
            company_id=target.company_id,
        )
        return MarkEstimate(res.value, res.low, res.high, res.grade)

    def predict(self, history: Sequence[LabeledRound], target: Target) -> float | None:
        est = self.predict_mark(history, target)
        return est.value if est else None
