"""Load config/model.yaml into typed, immutable objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "model.yaml"


@dataclass(frozen=True)
class Levers:
    drift_index: bool = False
    range_widening: bool = False
    signal: bool = False


@dataclass(frozen=True)
class Bucket:
    max_amount: float | None  # None means no upper bound
    sold_fraction: float


@dataclass(frozen=True)
class EngineConfig:
    levers: Levers = Levers()
    signal_cap: float = 0.10
    drift_shrink_years: float = 3.0
    z: float = 1.2816
    sigma_default: float = 0.9
    sigma_by_stage: dict[str, float] = field(default_factory=dict)
    min_months: float = 1.0
    index_grade_min_pairs: tuple[int, ...] = (30, 15, 5)
    grade_age_months: tuple[float, ...] = (12.0, 24.0, 36.0)
    quality_offset: dict[str, int] = field(
        default_factory=lambda: {"disclosed": 0, "inferred": 1, "unknown": 3}
    )


@dataclass(frozen=True)
class Config:
    stages: tuple[str, ...]
    sectors: tuple[str, ...]
    baseline_value_basis: str = "post_money"
    engine: EngineConfig = EngineConfig()
    test_fraction: float = 0.3
    selection_fraction: float = 0.2
    min_test_n: int = 20
    inference_buckets: tuple[Bucket, ...] = ()
    raw: dict[str, Any] | None = None


def _validate(cfg: Config) -> None:
    if cfg.baseline_value_basis not in ("post_money", "pre_money"):
        raise ValueError(
            f"baseline_value_basis must be post_money or pre_money, got {cfg.baseline_value_basis}"
        )
    unknown = set(cfg.engine.sigma_by_stage) - set(cfg.stages)
    if unknown:
        raise ValueError(f"sigma_by_stage has unknown stages: {sorted(unknown)}")
    if not 0 < cfg.test_fraction < 1:
        raise ValueError("backtest.test_fraction must be between 0 and 1")
    if not 0 < cfg.selection_fraction < 1 - cfg.test_fraction:
        raise ValueError("backtest.selection_fraction must leave room for training rounds")
    if cfg.engine.signal_cap < 0:
        raise ValueError("engine.signal_cap must be non negative")
    caps = [b.max_amount for b in cfg.inference_buckets]
    finite = [c for c in caps if c is not None]
    if finite != sorted(finite) or (None in caps and caps.index(None) != len(caps) - 1):
        raise ValueError("inference buckets must be sorted by max_amount, open ended last")
    if any(not 0 < b.sold_fraction <= 1 for b in cfg.inference_buckets):
        raise ValueError("inference sold_fraction must be in (0, 1]")


def load_config(path: Path | None = None) -> Config:
    data = yaml.safe_load((path or DEFAULT_CONFIG).read_text(encoding="utf-8")) or {}
    eng = data.get("engine", {}) or {}
    levers = Levers(**{k: bool(v) for k, v in (eng.get("levers") or {}).items()})
    defaults = EngineConfig()
    engine = EngineConfig(
        levers=levers,
        signal_cap=float(eng.get("signal_cap", defaults.signal_cap)),
        drift_shrink_years=float(eng.get("drift_shrink_years", defaults.drift_shrink_years)),
        z=float(eng.get("z", defaults.z)),
        sigma_default=float(eng.get("sigma_default", defaults.sigma_default)),
        sigma_by_stage={k: float(v) for k, v in (eng.get("sigma_by_stage") or {}).items()},
        min_months=float(eng.get("min_months", defaults.min_months)),
        index_grade_min_pairs=tuple(
            int(x) for x in eng.get("index_grade_min_pairs", defaults.index_grade_min_pairs)
        ),
        grade_age_months=tuple(
            float(x) for x in eng.get("grade_age_months", defaults.grade_age_months)
        ),
        quality_offset={
            **defaults.quality_offset,
            **{k: int(v) for k, v in (eng.get("quality_offset") or {}).items()},
        },
    )
    bt = data.get("backtest", {}) or {}
    buckets = tuple(
        Bucket(
            None if b.get("max_amount") is None else float(b["max_amount"]),
            float(b["sold_fraction"]),
        )
        for b in (data.get("inference", {}) or {}).get("buckets", [])
    )
    cfg = Config(
        stages=tuple(data["stages"]),
        sectors=tuple(data["sectors"]),
        baseline_value_basis=data.get("baseline_value_basis", "post_money"),
        engine=engine,
        test_fraction=float(bt.get("test_fraction", 0.3)),
        selection_fraction=float(bt.get("selection_fraction", 0.2)),
        min_test_n=int(bt.get("min_test_n", 20)),
        inference_buckets=buckets,
        raw=data,
    )
    _validate(cfg)
    return cfg
