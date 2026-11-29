"""FastAPI app.

Successful responses from the data routes carry an as of time and an evidence list. The list can
be empty. /health returns only a status.

* mark and simulations: range, grade and evidence are filled. A mark's override is empty unless a
  company event applies.
* rounds: range and grade are empty when there is no usable round and no company event. Evidence
  is empty when there are no rounds. Fields of a single round, such as amount or value, can be
  empty.
* positions: a position that cannot be valued has an error and empty value, range, grade,
  multiple and evidence, inside a successful response. Multiple is also empty when nothing was
  invested. The total grade is empty when no position was valued, and the total value and range
  are then zero.
* indices: range and grade are filled. Evidence is empty when there are no labeled rounds in that
  stage and sector.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException

from markengine.config import load_config
from markengine.schemas import (
    IndexOut,
    MarkOut,
    PositionsIn,
    PositionsOut,
    RoundsOut,
    SimulationIn,
    SimulationOut,
)
from markengine.service import NoEvidenceError, NotFoundError, open_service


def create_app(
    db_path: Path | str,
    config_path: Path | None = None,
    clock: Callable[[], datetime] | None = None,
) -> FastAPI:
    config = load_config(config_path)
    app = FastAPI(title="markengine", version="0.1.0")

    def guarded(fn):
        try:
            with open_service(db_path, config, clock=clock) as svc:
                return fn(svc)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except NoEvidenceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/companies/{company_id}/mark", response_model=MarkOut)
    def company_mark(company_id: int, as_of: date | None = None) -> MarkOut:
        return guarded(lambda svc: svc.mark(company_id, as_of))

    @app.get("/companies/{company_id}/rounds", response_model=RoundsOut)
    def company_rounds(company_id: int, as_of: date | None = None) -> RoundsOut:
        return guarded(lambda svc: svc.rounds(company_id, as_of))

    @app.post("/positions/mark", response_model=PositionsOut)
    def positions_mark(body: PositionsIn) -> PositionsOut:
        return guarded(lambda svc: svc.positions(body))

    @app.get("/indices/{stage}/{sector}", response_model=IndexOut)
    def index(stage: str, sector: str, as_of: date | None = None) -> IndexOut:
        return guarded(lambda svc: svc.index(stage, sector, as_of))

    @app.post("/simulations", response_model=SimulationOut)
    def simulations(body: SimulationIn) -> SimulationOut:
        return guarded(lambda svc: svc.simulate(body))

    return app
