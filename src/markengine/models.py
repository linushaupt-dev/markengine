"""Model registry for the backtest CLI."""

from __future__ import annotations

from markengine.backtest import BaselineLastRound, Model
from markengine.config import Config
from markengine.engine import Engine


def make_model(name: str, config: Config) -> Model:
    if name == "baseline":
        return BaselineLastRound(basis=config.baseline_value_basis)
    if name == "engine":
        return Engine(config)
    raise KeyError(f"unknown model {name!r}; available: baseline, engine")
