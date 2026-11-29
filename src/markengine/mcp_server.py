"""MCP server exposing the same operations as the REST API."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from markengine.config import load_config
from markengine.schemas import PositionsIn, SimulationIn
from markengine.service import NoEvidenceError, NotFoundError, open_service


def _d(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def create_server(
    db_path: Path | str,
    config_path: Path | None = None,
    clock: Callable[[], datetime] | None = None,
) -> MCPServer:
    config = load_config(config_path)
    server = MCPServer("markengine")

    def run(fn) -> dict[str, Any]:
        try:
            with open_service(db_path, config, clock=clock) as svc:
                return fn(svc).model_dump(mode="json")
        except (NotFoundError, NoEvidenceError, ValueError) as exc:
            # anticipated failures: the model sees the message instead of a crash
            raise ToolError(str(exc)) from exc

    @server.tool()
    def get_company_mark(company_id: int, as_of: str | None = None) -> dict[str, Any]:
        """Mark a company: value, range, grade, as of time and evidence. as_of is YYYY-MM-DD."""
        return run(lambda svc: svc.mark(company_id, _d(as_of)))

    @server.tool()
    def get_company_rounds(company_id: int, as_of: str | None = None) -> dict[str, Any]:
        """List labeled rounds and Form D rounds for a company with flags and evidence."""
        return run(lambda svc: svc.rounds(company_id, _d(as_of)))

    @server.tool()
    def mark_positions(positions: list[dict[str, Any]], as_of: str | None = None) -> dict[str, Any]:
        """Value positions. Each position: company_id, kind (equity or safe), invested, and
        cap for a safe or ownership_fraction for equity."""
        return run(
            lambda svc: svc.positions(
                PositionsIn.model_validate({"positions": positions, "as_of": as_of})
            )
        )

    @server.tool()
    def get_index(stage: str, sector: str, as_of: str | None = None) -> dict[str, Any]:
        """Stage and sector drift index fitted from labeled rounds."""
        return run(lambda svc: svc.index(stage, sector, _d(as_of)))

    @server.tool()
    def run_simulation(
        company_id: int,
        horizon_months: float,
        n_paths: int = 5000,
        seed: int = 0,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        """Simulate the company value distribution at a horizon."""
        return run(
            lambda svc: svc.simulate(
                SimulationIn(
                    company_id=company_id,
                    horizon_months=horizon_months,
                    n_paths=n_paths,
                    seed=seed,
                    as_of=_d(as_of),
                )
            )
        )

    return server
