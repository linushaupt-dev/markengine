"""Pydantic models shared by the service, the REST API and the MCP server."""

from __future__ import annotations

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class Range(BaseModel):
    low: float
    high: float


class EvidenceItem(BaseModel):
    kind: str  # labeled_round, form_d, company_event, config
    description: str
    url: str | None = None
    date: dt.date | None = None


class OtherSource(BaseModel):
    """A source that was known on the mark date and was NOT used as the basis of the mark."""

    kind: Literal["form_d", "labeled_round"]
    date: dt.date
    relation: Literal["dated_after_basis", "same_date_as_basis", "dated_before_basis"]
    amount: float | None
    value: float | None  # inferred for Form D, entered for a labeled round, None if not valued
    flags: list[str] = Field(default_factory=list)
    evidence: EvidenceItem


class MarkOut(BaseModel):
    company_id: int
    company_name: str
    value: float
    range: Range
    grade: str
    quality: Literal["disclosed", "inferred", "unknown"]
    as_of: dt.datetime  # when this was computed
    valuation_date: dt.date  # the date the mark is for
    last_round_date: dt.date
    months_since_round: float
    model_version: str
    override: str | None = None
    evidence: list[EvidenceItem]
    inputs: dict[str, Any]
    notes: list[str] = Field(default_factory=list)
    other_sources: list[OtherSource] = Field(default_factory=list)
    archived_mark_id: int | None = None


class RoundOut(BaseModel):
    source: Literal["labeled", "form_d"]
    round_date: dt.date | None
    instrument: str | None  # safe, priced, or the Form D instrument hint
    amount: float | None
    value: float | None
    value_kind: Literal["disclosed_pre_money_or_cap", "inferred_post_money"] | None
    stage: str | None = None
    sector: str | None = None
    usable_for_mark: bool
    flags: list[str] = Field(default_factory=list)
    evidence: EvidenceItem


class RoundsOut(BaseModel):
    company_id: int
    company_name: str
    as_of: dt.datetime
    rounds: list[RoundOut]
    range: Range | None = None  # current mark range, if a mark can be made
    grade: str | None = None
    evidence: list[EvidenceItem]


class IndexOut(BaseModel):
    stage: str
    sector: str
    as_of: dt.datetime
    annual_log_drift: float
    annual_factor: float
    range: Range  # annual factor +/- z * sigma(stage), sigma is a config placeholder
    grade: str
    n_pairs: int
    exposure_years: float
    fitted: bool
    lever_enabled: bool
    evidence: list[EvidenceItem]
    notes: list[str] = Field(default_factory=list)


class PositionIn(BaseModel):
    company_id: int
    kind: Literal["equity", "safe"]
    invested: float = Field(ge=0)
    cap: float | None = Field(default=None, gt=0)
    ownership_fraction: float | None = Field(default=None, gt=0, le=1)

    @model_validator(mode="after")
    def _needs(self) -> PositionIn:
        if self.kind == "safe" and self.cap is None:
            raise ValueError("a safe position needs cap")
        if self.kind == "equity" and self.ownership_fraction is None:
            raise ValueError("an equity position needs ownership_fraction")
        return self


class PositionsIn(BaseModel):
    positions: list[PositionIn] = Field(min_length=1, max_length=500)
    as_of: dt.date | None = None


class PositionOut(BaseModel):
    company_id: int
    kind: str
    invested: float
    value: float | None = None
    range: Range | None = None
    grade: str | None = None
    multiple: float | None = None
    error: str | None = None
    evidence: list[EvidenceItem] = Field(default_factory=list)


class PositionsOut(BaseModel):
    as_of: dt.datetime
    valuation_date: dt.date
    positions: list[PositionOut]
    total_invested: float
    total_value: float
    range: Range  # sum of position bounds, a wide bound and not a confidence interval
    grade: str | None  # worst grade among valued positions
    evidence: list[EvidenceItem]
    notes: list[str] = Field(default_factory=list)


class SimulationIn(BaseModel):
    company_id: int
    horizon_months: float = Field(gt=0, le=120)
    n_paths: int = Field(default=5000, ge=100, le=20000)
    seed: int = 0
    as_of: dt.date | None = None


class SimulationOut(BaseModel):
    company_id: int
    company_name: str
    as_of: dt.datetime
    valuation_date: dt.date
    horizon_date: dt.date
    horizon_months: float
    n_paths: int
    seed: int
    current_value: float
    percentiles: dict[str, float]  # p05, p25, p50, p75, p95
    mean: float
    range: Range  # p10 to p90
    grade: str  # grade the mark would have at the horizon, on today's evidence
    model_version: str
    evidence: list[EvidenceItem]
    notes: list[str] = Field(default_factory=list)
