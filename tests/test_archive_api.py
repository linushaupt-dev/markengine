"""Milestone 4: archive, scoring job, service, REST API and MCP server.

All data here is SYNTHETIC and created inside the test. It is never a reported result.
"""

import asyncio
import json
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver.exceptions import ToolError

from markengine import archive, cli, storage
from markengine.api import create_app
from markengine.config import load_config
from markengine.mcp_server import create_server
from markengine.schemas import EvidenceItem
from markengine.service import MIXED_SECURITIES_WARNING, open_service

NOW = datetime(2026, 11, 8, 12, 0, tzinfo=UTC)
CONFIG = load_config()


def clock() -> datetime:
    return NOW


def add_company(conn: sqlite3.Connection, cid: int, name: str = "Synthco") -> None:
    conn.execute(
        "INSERT INTO companies (id, cik, name, normalized_name) VALUES (?,?,?,?)",
        (cid, f"{cid:010d}", name, name.lower()),
    )


def add_labeled(conn, cid, day, cap, amount=1_000_000.0, instrument="safe", stage="seed"):
    conn.execute(
        "INSERT INTO labeled_rounds (company_id, round_date, instrument, amount, "
        "cap_or_pre_money, stage, sector, source_url, notes) VALUES (?,?,?,?,?,?,?,?,?)",
        (cid, day, instrument, amount, cap, stage, "software", "https://example.test/x",
         "SYNTHETIC"),
    )  # fmt: skip


def add_form_d(conn, cid, day, sold, accession="0000000001-26-000001", operating=1, hint="unknown",
               types="equity", filed=None, previous=None, sold_flag=None):
    conn.execute(
        "INSERT INTO filings (accession, company_id, cik, submission_type, filing_date, "
        "is_amendment, previous_accession, date_first_sale, security_types, total_amount_sold, "
        "total_sold_flag, investors_count, instrument_hint, is_operating_candidate, source_url) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (accession, cid, f"{cid:010d}", "D/A" if previous else "D", filed or day,
         int(bool(previous)), previous, day, types, sold, sold_flag, 4, hint, operating,
         "https://example.test/d"),
    )
    storage.rebuild_rounds(conn)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "t.db"
    conn = storage.connect(path)
    add_company(conn, 1)
    add_company(conn, 2, "Formdco")
    add_company(conn, 3, "Empty")
    add_labeled(conn, 1, "2025-01-01", 8_000_000.0, 2_000_000.0, "priced")
    add_form_d(conn, 2, "2026-05-01", "1000000")
    conn.commit()
    conn.close()
    return path


@pytest.fixture
def client(db: Path) -> TestClient:
    return TestClient(create_app(db, clock=clock))


# ------------------------------------------------------------------ archive


def test_marks_table_is_append_only(db: Path) -> None:
    conn = storage.connect(db)
    mid = archive.record_mark(
        conn, company_id=1, valuation_date=date(2026, 1, 1), model_version="v", value=1.0,
        low=0.5, high=2.0, grade="B", inputs={"a": 1}, evidence=[], created_at=NOW,
    )  # fmt: skip
    with pytest.raises(sqlite3.DatabaseError, match="append only"):
        conn.execute("UPDATE marks SET value = 2 WHERE id = ?", (mid,))
    with pytest.raises(sqlite3.DatabaseError, match="append only"):
        conn.execute("DELETE FROM marks WHERE id = ?", (mid,))


def test_record_mark_stores_inputs_evidence_version_and_timestamp(db: Path) -> None:
    conn = storage.connect(db)
    ev = EvidenceItem(kind="labeled_round", description="d", url="https://example.test/x")
    archive.record_mark(
        conn, company_id=1, valuation_date=date(2026, 1, 1), model_version="engine-v1",
        value=1.0, low=0.5, high=2.0, grade="B", inputs={"k": "v"}, evidence=[ev], created_at=NOW,
    )  # fmt: skip
    row = conn.execute("SELECT * FROM marks").fetchone()
    assert row["model_version"] == "engine-v1"
    assert row["created_at"] == NOW.isoformat()
    assert json.loads(row["inputs_json"]) == {"k": "v"}
    assert json.loads(row["evidence_json"])[0]["url"] == "https://example.test/x"


def test_identical_repeat_mark_is_not_stored_twice(client: TestClient, db: Path) -> None:
    client.get("/companies/1/mark?as_of=2026-01-01")
    client.get("/companies/1/mark?as_of=2026-01-01")
    conn = storage.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM marks").fetchone()[0] == 1
    client.get("/companies/1/mark?as_of=2026-06-01")
    assert conn.execute("SELECT COUNT(*) FROM marks").fetchone()[0] == 2


def test_event_requires_source_url_and_acquisition_price(db: Path) -> None:
    conn = storage.connect(db)
    with pytest.raises(ValueError):
        archive.add_event(conn, 1, "shutdown", date(2026, 1, 1), "not a url")
    with pytest.raises(ValueError, match="positive price"):
        archive.add_event(conn, 1, "acquisition", date(2026, 1, 1), "https://example.test/e")
    with pytest.raises(sqlite3.DatabaseError):  # the schema check holds even without Python
        conn.execute(
            "INSERT INTO company_events (company_id, kind, event_date, source_url) "
            "VALUES (1, 'acquisition', '2026-01-01', 'https://example.test/e')"
        )


def test_score_job_scores_against_next_round_only(client: TestClient, db: Path) -> None:
    client.get("/companies/1/mark?as_of=2025-06-01")
    conn = storage.connect(db)
    s = archive.score_marks(conn, NOW)
    assert (s.newly_scored, s.waiting_for_new_round) == (0, 1)
    add_labeled(conn, 1, "2025-12-01", 12_000_000.0, 3_000_000.0, "priced")
    conn.commit()
    s = archive.score_marks(conn, NOW)
    assert s.newly_scored == 1
    row = conn.execute("SELECT * FROM mark_scores").fetchone()
    assert row["actual_value"] == 12_000_000.0
    assert row["abs_log_error"] == pytest.approx(abs(__import__("math").log(10_000_000 / 12e6)))
    # a second run does not rescore
    assert archive.score_marks(conn, NOW).newly_scored == 0
    assert archive.score_report(conn)["n"] == 1


def test_score_job_skips_overridden_marks(client: TestClient, db: Path) -> None:
    conn = storage.connect(db)
    archive.add_event(conn, 1, "shutdown", date(2025, 3, 1), "https://example.test/e")
    client.get("/companies/1/mark?as_of=2025-06-01")
    add_labeled(conn, 1, "2025-12-01", 12_000_000.0, 3_000_000.0, "priced")
    conn.commit()
    s = archive.score_marks(conn, NOW)
    assert (s.newly_scored, s.skipped_overridden) == (0, 1)


def test_cli_marks_score_and_event_add(db: Path, capsys) -> None:
    assert cli.main(["--db", str(db), "marks", "score"]) == 0
    code = cli.main(
        ["--db", str(db), "event", "add", "--company-id", "1", "--kind", "acquisition",
         "--date", "2026-02-01", "--source-url", "https://example.test/e"]
    )  # fmt: skip
    assert code == 2  # acquisition without a price is rejected
    assert "error" in capsys.readouterr().err


# --------------------------------------------------------------------- API


def test_mark_labeled_round_has_range_grade_asof_and_evidence(client: TestClient) -> None:
    r = client.get("/companies/1/mark?as_of=2026-01-01")
    assert r.status_code == 200
    body = r.json()
    # priced round: pre money 8m + 2m raise = 10m post money, levers off so value equals v0
    assert body["value"] == pytest.approx(10_000_000.0)
    assert body["range"]["low"] < body["value"] < body["range"]["high"]
    assert body["quality"] == "disclosed"
    assert body["grade"] == "A"
    assert body["as_of"].startswith("2026-11-08")
    assert body["evidence"][0]["url"] == "https://example.test/x"
    assert body["archived_mark_id"] is not None


def test_mark_from_form_d_is_inferred_and_lower_grade(client: TestClient) -> None:
    body = client.get("/companies/2/mark?as_of=2026-06-01").json()
    # 1,000,000 sold, bucket fraction 0.20 so implied post money 5,000,000
    assert body["value"] == pytest.approx(5_000_000.0)
    assert body["quality"] == "inferred"
    assert body["grade"] == "B"
    assert any(e["kind"] == "form_d" and e["url"] for e in body["evidence"])
    assert any("inferred" in n for n in body["notes"])


def test_mark_errors(client: TestClient) -> None:
    assert client.get("/companies/99/mark").status_code == 404
    assert client.get("/companies/3/mark").status_code == 422


def test_fund_and_safe_form_d_never_become_a_mark(db: Path) -> None:
    conn = storage.connect(db)
    add_company(conn, 4, "Fundco")
    add_form_d(conn, 4, "2026-05-01", "1000000", "0000000002-26-000001", operating=0)
    add_company(conn, 5, "Safeco")
    add_form_d(conn, 5, "2026-05-01", "1000000", "0000000003-26-000001", hint="safe")
    conn.commit()
    c = TestClient(create_app(db, clock=clock))
    assert c.get("/companies/4/mark").status_code == 422
    assert c.get("/companies/5/mark").status_code == 422
    rounds = c.get("/companies/4/rounds").json()
    assert rounds["rounds"][0]["usable_for_mark"] is False
    assert any(f.startswith("not_operating_candidate") for f in rounds["rounds"][0]["flags"])


def test_unparseable_form_d_amount_is_not_valued(db: Path) -> None:
    conn = storage.connect(db)
    add_company(conn, 6, "Indef")
    add_form_d(conn, 6, "2026-05-01", None, "0000000004-26-000001", sold_flag="indefinite")
    conn.commit()
    c = TestClient(create_app(db, clock=clock))
    assert c.get("/companies/6/mark").status_code == 422
    row = c.get("/companies/6/rounds").json()["rounds"][0]
    assert row["value"] is None
    assert "amount_indefinite" in row["flags"]


def test_shutdown_and_acquisition_override_model(db: Path) -> None:
    conn = storage.connect(db)
    archive.add_event(conn, 1, "acquisition", date(2026, 3, 1), "https://example.test/e", 25e6)
    add_company(conn, 7, "Gone")
    add_labeled(conn, 7, "2025-01-01", 5e6, 1e6, "priced")
    archive.add_event(conn, 7, "shutdown", date(2026, 3, 1), "https://example.test/e2")
    conn.close()
    c = TestClient(create_app(db, clock=clock))
    acq = c.get("/companies/1/mark?as_of=2026-06-01").json()
    assert acq["override"] == "acquisition"
    assert acq["value"] == 25e6
    assert any(e["kind"] == "company_event" for e in acq["evidence"])
    gone = c.get("/companies/7/mark?as_of=2026-06-01").json()
    assert (gone["override"], gone["value"], gone["range"]) == (
        "shutdown", 0.0, {"low": 0.0, "high": 0.0}
    )  # fmt: skip
    # before the event the model mark still applies
    assert c.get("/companies/1/mark?as_of=2026-01-01").json()["override"] is None


def test_mark_ignores_rounds_after_as_of(db: Path) -> None:
    conn = storage.connect(db)
    add_labeled(conn, 1, "2026-03-01", 80e6, 20e6, "priced")
    conn.commit()
    c = TestClient(create_app(db, clock=clock))
    assert c.get("/companies/1/mark?as_of=2026-01-01").json()["value"] == pytest.approx(10e6)
    assert c.get("/companies/1/mark?as_of=2026-04-01").json()["value"] == pytest.approx(100e6)


def test_rounds_endpoint(client: TestClient) -> None:
    body = client.get("/companies/1/rounds").json()
    assert body["rounds"][0]["source"] == "labeled"
    assert body["range"] is not None and body["grade"] is not None
    assert body["evidence"] and body["as_of"]
    assert client.get("/companies/99/rounds").status_code == 404
    assert client.get("/companies/1/rounds").json()["rounds"][0]["evidence"]["url"]


def test_rounds_does_not_write_marks(client: TestClient, db: Path) -> None:
    client.get("/companies/1/rounds")
    assert storage.connect(db).execute("SELECT COUNT(*) FROM marks").fetchone()[0] == 0


def test_index_endpoint_unfitted_and_validation(client: TestClient) -> None:
    body = client.get("/indices/seed/software").json()
    assert body["fitted"] is False
    assert body["annual_factor"] == pytest.approx(1.0)
    assert body["grade"] == "D"
    assert body["range"]["low"] < 1.0 < body["range"]["high"]
    assert "evidence" in body and "as_of" in body
    assert client.get("/indices/nonsense/software").status_code == 422
    assert client.get("/indices/seed/nonsense").status_code == 422


def test_index_endpoint_fitted_from_labeled_pairs(db: Path) -> None:
    conn = storage.connect(db)
    for i in range(10, 14):
        add_company(conn, i, f"Grow{i}")
        add_labeled(conn, i, "2024-01-01", 1e6, 1e6)
        add_labeled(conn, i, "2025-01-01", 2e6, 1e6)
    conn.commit()
    body = TestClient(create_app(db, clock=clock)).get("/indices/seed/software").json()
    assert body["fitted"] is True
    assert body["n_pairs"] == 4
    assert body["annual_factor"] > 1.0
    assert len(body["evidence"]) >= 4


def test_positions_endpoint(client: TestClient) -> None:
    payload = {
        "as_of": "2026-01-01",
        "positions": [
            {"company_id": 1, "kind": "safe", "invested": 100_000, "cap": 5_000_000},
            {"company_id": 1, "kind": "equity", "invested": 50_000, "ownership_fraction": 0.01},
            {"company_id": 3, "kind": "equity", "invested": 10_000, "ownership_fraction": 0.01},
        ],
    }
    r = client.post("/positions/mark", json=payload)
    assert r.status_code == 200
    body = r.json()
    safe, eq, bad = body["positions"]
    assert safe["value"] == pytest.approx(100_000 * 10e6 / 5e6)  # I * max(1, V / C)
    assert eq["value"] == pytest.approx(0.01 * 10e6)
    assert bad["error"] and bad["value"] is None
    assert body["total_value"] == pytest.approx(safe["value"] + eq["value"])
    assert body["grade"] and body["as_of"] and body["evidence"] and body["range"]


def test_positions_safe_below_cap_returns_invested(client: TestClient) -> None:
    payload = {"positions": [{"company_id": 1, "kind": "safe", "invested": 1000, "cap": 50e6}]}
    body = client.post("/positions/mark", json=payload).json()
    assert body["positions"][0]["value"] == pytest.approx(1000)


def test_positions_validation(client: TestClient) -> None:
    for pos in (
        {"company_id": 1, "kind": "safe", "invested": 1},
        {"company_id": 1, "kind": "equity", "invested": 1},
    ):
        assert client.post("/positions/mark", json={"positions": [pos]}).status_code == 422
    assert client.post("/positions/mark", json={"positions": []}).status_code == 422


def test_simulation_endpoint_deterministic_and_ordered(client: TestClient) -> None:
    payload = {"company_id": 1, "horizon_months": 12, "n_paths": 1000, "seed": 7,
               "as_of": "2026-01-01"}  # fmt: skip
    a = client.post("/simulations", json=payload).json()
    b = client.post("/simulations", json=payload).json()
    assert a == b
    p = a["percentiles"]
    assert p["p05"] < p["p25"] < p["p50"] < p["p75"] < p["p95"]
    assert a["range"]["low"] < a["current_value"] * 1.0001 < a["range"]["high"] * 1.5
    assert a["grade"] and a["evidence"] and a["as_of"]
    assert client.post("/simulations", json={**payload, "company_id": 99}).status_code == 404
    assert client.post("/simulations", json={**payload, "n_paths": 5}).status_code == 422


def test_simulation_of_shutdown_company_is_degenerate(db: Path) -> None:
    conn = storage.connect(db)
    archive.add_event(conn, 1, "shutdown", date(2025, 6, 1), "https://example.test/e")
    conn.close()
    c = TestClient(create_app(db, clock=clock))
    body = c.post("/simulations", json={"company_id": 1, "horizon_months": 6}).json()
    assert body["mean"] == 0.0 and body["percentiles"]["p95"] == 0.0


# --------------------------------------------------------------------- MCP


def test_mcp_exposes_the_same_five_operations(db: Path) -> None:
    server = create_server(db, clock=clock)
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {
        "get_company_mark", "get_company_rounds", "mark_positions", "get_index", "run_simulation",
    }  # fmt: skip


def test_mcp_mark_matches_api(db: Path) -> None:
    api = TestClient(create_app(db, clock=clock)).get("/companies/1/mark?as_of=2026-01-01").json()
    server = create_server(db, clock=clock)
    res = asyncio.run(
        server.call_tool("get_company_mark", {"company_id": 1, "as_of": "2026-01-01"})
    )
    mcp = res.structured_content
    assert mcp["value"] == api["value"]
    assert mcp["range"] == api["range"] and mcp["grade"] == api["grade"]
    assert mcp["evidence"] == api["evidence"]


def test_mcp_errors_become_tool_errors(db: Path) -> None:
    server = create_server(db, clock=clock)
    with pytest.raises(ToolError, match="unknown company"):
        asyncio.run(server.call_tool("get_company_mark", {"company_id": 99}))
    with pytest.raises(ToolError, match="unknown stage"):
        asyncio.run(server.call_tool("get_index", {"stage": "x", "sector": "software"}))


def test_mcp_positions_and_simulation(db: Path) -> None:
    server = create_server(db, clock=clock)
    position = {"company_id": 1, "kind": "equity", "invested": 1, "ownership_fraction": 0.1}
    pos_args = {"positions": [position], "as_of": "2026-01-01"}
    pos = asyncio.run(server.call_tool("mark_positions", pos_args)).structured_content
    assert pos["positions"][0]["value"] == pytest.approx(1e6)
    sim_args = {"company_id": 1, "horizon_months": 6, "as_of": "2026-01-01"}
    sim = asyncio.run(server.call_tool("run_simulation", sim_args)).structured_content
    assert sim["percentiles"]["p50"] > 0


# ---------------------------------------------------------------- point in time


def test_form_d_filed_after_the_mark_date_is_not_used(db: Path) -> None:
    conn = storage.connect(db)
    add_company(conn, 8, "Lateco")
    add_form_d(conn, 8, "2026-01-10", "1000000", "0000000008-26-000001", filed="2026-04-01")
    conn.commit()
    c = TestClient(create_app(db, clock=clock))
    assert c.get("/companies/8/mark?as_of=2026-02-01").status_code == 422
    assert c.get("/companies/8/rounds?as_of=2026-02-01").json()["rounds"] == []
    assert c.get("/companies/8/mark?as_of=2026-04-01").status_code == 200


def test_later_amendment_does_not_change_an_earlier_mark(db: Path) -> None:
    conn = storage.connect(db)
    add_company(conn, 9, "Amendco")
    add_form_d(conn, 9, "2026-01-10", "1000000", "0000000009-26-000001", filed="2026-01-20")
    add_form_d(conn, 9, "2026-01-10", "2000000", "0000000009-26-000002", filed="2026-06-01",
               previous="0000000009-26-000001")
    conn.commit()
    c = TestClient(create_app(db, clock=clock))
    before = c.get("/companies/9/mark?as_of=2026-03-01").json()
    after = c.get("/companies/9/mark?as_of=2026-07-01").json()
    assert before["value"] == pytest.approx(5_000_000.0)
    assert after["value"] == pytest.approx(10_000_000.0)


def test_undated_predecessor_is_known_only_through_its_amendment(db: Path) -> None:
    conn = storage.connect(db)
    add_company(conn, 10, "Chainco")
    add_form_d(conn, 10, "2026-01-10", "1000000", "0000000010-26-000001")
    conn.execute("UPDATE filings SET filing_date = NULL WHERE accession = '0000000010-26-000001'")
    add_form_d(conn, 10, "2026-01-10", "1000000", "0000000010-26-000002", filed="2026-05-01",
               previous="0000000010-26-000001")
    conn.commit()
    conn.close()
    conn = storage.connect(db)
    assert storage.rounds_as_of(conn, 10, date(2026, 4, 1)) == []
    (row,) = storage.rounds_as_of(conn, 10, date(2026, 5, 1))
    assert row["n_filings"] == 2 and row["chain_complete"] == 1


# ---------------------------------------------------------------- equity only


@pytest.mark.parametrize("types", ["debt", "option", "option,security_to_be_acquired", ""])
def test_non_equity_offering_gets_no_equity_value(db: Path, types: str) -> None:
    conn = storage.connect(db)
    add_company(conn, 11, "Debtco")
    add_form_d(conn, 11, "2026-05-01", "1000000", "0000000011-26-000001", types=types)
    conn.commit()
    c = TestClient(create_app(db, clock=clock))
    assert c.get("/companies/11/mark?as_of=2026-06-01").status_code == 422
    (row,) = c.get("/companies/11/rounds?as_of=2026-06-01").json()["rounds"]
    assert row["value"] is None and row["usable_for_mark"] is False
    assert "no_equity_security" in row["flags"]


def test_equity_with_debt_is_flagged(db: Path) -> None:
    conn = storage.connect(db)
    add_company(conn, 12, "Mixco")
    add_form_d(conn, 12, "2026-05-01", "1000000", "0000000012-26-000001", types="equity,debt")
    conn.commit()
    c = TestClient(create_app(db, clock=clock))
    (row,) = c.get("/companies/12/rounds?as_of=2026-06-01").json()["rounds"]
    assert row["usable_for_mark"] is True and "mixed_security_types" in row["flags"]


# -------------------------------------------------- mixed equity and debt warning


def mixed_company(db: Path, types: str = "equity,debt") -> None:
    conn = storage.connect(db)
    add_company(conn, 13, "Mixco")
    add_form_d(conn, 13, "2026-05-01", "1000000", "0000000013-26-000001", types=types)
    conn.commit()
    conn.close()


def outputs(db: Path, company_id: int = 13) -> dict[str, list[str]]:
    """Notes of every output that carries them: service, REST and MCP."""
    day = "2026-06-01"
    position = {"company_id": company_id, "kind": "equity", "invested": 1,
                "ownership_fraction": 0.1}  # fmt: skip
    positions = {"positions": [position], "as_of": day}
    sim = {"company_id": company_id, "horizon_months": 6, "as_of": day}
    api = TestClient(create_app(db, clock=clock))
    server = create_server(db, clock=clock)

    def mcp(name: str, args: dict) -> list[str]:
        return asyncio.run(server.call_tool(name, args)).structured_content["notes"]

    with open_service(db, load_config(), clock=clock) as svc:
        service = svc.mark(company_id, date(2026, 6, 1), persist=False).notes
    return {
        "service": service,
        "api mark": api.get(f"/companies/{company_id}/mark?as_of={day}").json()["notes"],
        "api positions": api.post("/positions/mark", json=positions).json()["notes"],
        "api simulation": api.post("/simulations", json=sim).json()["notes"],
        "mcp mark": mcp("get_company_mark", {"company_id": company_id, "as_of": day}),
        "mcp positions": mcp("mark_positions", positions),
        "mcp simulation": mcp("run_simulation", sim),
    }


def warned(notes: list[str]) -> bool:
    return any(MIXED_SECURITIES_WARNING in n for n in notes)


def test_mixed_filing_used_as_basis_is_warned_everywhere(db: Path) -> None:
    mixed_company(db)
    result = outputs(db)
    assert {name for name, notes in result.items() if warned(notes)} == set(result)
    assert result["service"][0] == MIXED_SECURITIES_WARNING
    for words in ("both equity and debt", "whole amount sold", "may include debt", "distorted"):
        assert words in MIXED_SECURITIES_WARNING


def test_warning_does_not_change_the_mark_or_the_flags(db: Path) -> None:
    mixed_company(db)
    conn = storage.connect(db)
    add_company(conn, 14, "Plainco")
    add_form_d(conn, 14, "2026-05-01", "1000000", "0000000014-26-000001")
    conn.commit()
    conn.close()
    c = TestClient(create_app(db, clock=clock))
    mixed = c.get("/companies/13/mark?as_of=2026-06-01").json()
    plain = c.get("/companies/14/mark?as_of=2026-06-01").json()
    for key in ("value", "range", "grade", "quality"):
        assert mixed[key] == plain[key]
    assert mixed["inputs"]["basis_source"] == "form_d"
    (row,) = c.get("/companies/13/rounds?as_of=2026-06-01").json()["rounds"]
    assert row["flags"] == ["mixed_security_types"] and row["usable_for_mark"] is True


def test_unmixed_basis_has_no_warning(db: Path) -> None:
    mixed_company(db, types="equity")
    assert not any(warned(notes) for notes in outputs(db).values())


def test_unused_older_mixed_filing_does_not_warn(db: Path) -> None:
    mixed_company(db)
    conn = storage.connect(db)
    add_form_d(conn, 13, "2026-05-20", "2000000", "0000000013-26-000002")
    conn.commit()
    conn.close()
    assert not any(warned(notes) for notes in outputs(db).values())


def test_entered_price_basis_has_no_warning(db: Path) -> None:
    mixed_company(db)
    conn = storage.connect(db)
    add_labeled(conn, 13, "2026-05-15", 9_000_000.0)
    conn.commit()
    conn.close()
    assert not any(warned(notes) for notes in outputs(db).values())
    body = TestClient(create_app(db, clock=clock)).get("/companies/13/mark?as_of=2026-06-01")
    (other,) = body.json()["other_sources"]
    assert "mixed_security_types" in other["flags"]


@pytest.mark.parametrize(("kind", "price"), [("shutdown", None), ("acquisition", 2e7)])
def test_company_event_override_has_no_warning(db: Path, kind: str, price: float | None) -> None:
    mixed_company(db)
    conn = storage.connect(db)
    archive.add_event(conn, 13, kind, date(2026, 5, 20), "https://example.test/e", price)
    conn.close()
    result = outputs(db)
    assert not any(warned(notes) for notes in result.values())
    body = TestClient(create_app(db, clock=clock)).get("/companies/13/mark?as_of=2026-06-01")
    assert body.json()["override"] == kind


def test_warning_leaves_the_archive_unchanged(db: Path) -> None:
    mixed_company(db)
    c = TestClient(create_app(db, clock=clock))
    first = c.get("/companies/13/mark?as_of=2026-06-01").json()
    again = c.get("/companies/13/mark?as_of=2026-06-01").json()
    assert first["archived_mark_id"] == again["archived_mark_id"]
    conn = storage.connect(db)
    (row,) = conn.execute("SELECT * FROM marks").fetchall()
    assert "notes" not in row.keys()
    assert "debt" not in row["inputs_json"] + row["evidence_json"]


# ------------------------------------------- an entered price is never replaced by a filing
# db has company 1 with an entered priced round on 2025-01-01: pre 8,000,000 + 2,000,000.


def _mark(db: Path, as_of: str = "2026-06-01", company: int = 1) -> dict:
    return TestClient(create_app(db, clock=clock)).get(
        f"/companies/{company}/mark?as_of={as_of}"
    ).json()


@pytest.mark.parametrize(
    ("day", "sold"),
    [
        ("2025-01-10", "2000000"),  # the same raise, filed days later
        ("2025-06-01", "50000"),  # a small unrelated top up
        ("2025-06-01", "40000000"),  # even a large new raise: shown, not used
    ],
)
def test_newer_form_d_never_replaces_an_entered_price(db: Path, day: str, sold: str) -> None:
    conn = storage.connect(db)
    add_form_d(conn, 1, day, sold, "0000000020-26-000001")
    conn.commit()
    body = _mark(db)
    assert body["value"] == pytest.approx(10e6)
    assert body["quality"] == "disclosed" and body["inputs"]["basis_source"] == "labeled"
    (other,) = body["other_sources"]
    assert other["relation"] == "dated_after_basis" and other["kind"] == "form_d"
    assert other["amount"] == float(sold) and other["value"] == pytest.approx(
        float(sold) / (0.15 if float(sold) <= 500_000 or float(sold) > 10e6 else 0.20)
    )
    assert any("were not used" in n and "out of date" in n for n in body["notes"])
    assert body["inputs"]["unused_newer_form_d"]


def test_older_form_d_is_listed_without_a_newer_warning(db: Path) -> None:
    conn = storage.connect(db)
    add_form_d(conn, 1, "2024-03-01", "1000000", "0000000021-26-000001")
    conn.commit()
    body = _mark(db)
    assert body["value"] == pytest.approx(10e6)
    assert [o["relation"] for o in body["other_sources"]] == ["dated_before_basis"]
    assert body["notes"] == [] and body["inputs"]["unused_newer_form_d"] == []


def test_unvalued_newer_filings_are_still_shown(db: Path) -> None:
    conn = storage.connect(db)
    add_form_d(conn, 1, "2025-06-01", "1000000", "0000000022-26-000001", types="debt")
    add_form_d(conn, 1, "2025-07-01", "1000000", "0000000023-26-000001", hint="safe")
    conn.commit()
    others = _mark(db)["other_sources"]
    assert len(others) == 2 and {o["relation"] for o in others} == {"dated_after_basis"}
    flags = {f for o in others for f in o["flags"]}
    assert {"no_equity_security", "instrument_safe"} <= flags


def test_other_sources_are_point_in_time(db: Path) -> None:
    conn = storage.connect(db)
    add_form_d(conn, 1, "2025-02-01", "1000000", "0000000024-26-000001", filed="2026-05-01")
    conn.commit()
    assert _mark(db, "2026-04-01")["other_sources"] == []
    assert len(_mark(db, "2026-05-01")["other_sources"]) == 1


def test_form_d_is_used_until_a_price_is_entered(db: Path) -> None:
    conn = storage.connect(db)
    add_form_d(conn, 2, "2026-05-15", "50000", "0000000025-26-000001")
    conn.commit()
    body = _mark(db, company=2)  # no entered price: newest usable filing, older one listed
    assert body["quality"] == "inferred" and body["value"] == pytest.approx(50_000 / 0.15)
    assert [o["relation"] for o in body["other_sources"]] == ["dated_before_basis"]
    add_labeled(conn, 2, "2026-04-01", 8_000_000.0)
    conn.commit()
    body = _mark(db, company=2)
    assert body["quality"] == "disclosed" and body["value"] == pytest.approx(8e6)
    assert len(body["other_sources"]) == 2
    assert _mark(db, "2026-03-01", company=2).get("value") is None  # before any evidence


def test_two_entered_prices_on_one_date_are_not_hidden(db: Path) -> None:
    conn = storage.connect(db)
    add_labeled(conn, 1, "2025-01-01", 30_000_000.0, instrument="safe")
    conn.commit()
    body = _mark(db)
    assert body["value"] == pytest.approx(30e6)
    assert [(o["kind"], o["value"]) for o in body["other_sources"]] == [("labeled_round", 10e6)]
    assert any("disagree" in n for n in body["notes"])


def test_rounds_positions_and_simulation_show_the_conflict(db: Path) -> None:
    conn = storage.connect(db)
    add_form_d(conn, 1, "2025-06-01", "50000", "0000000026-26-000001")
    conn.commit()
    c = TestClient(create_app(db, clock=clock))
    rows = c.get("/companies/1/rounds?as_of=2026-06-01").json()["rounds"]
    (fd,) = [r for r in rows if r["source"] == "form_d"]
    assert fd["usable_for_mark"] is False and "not_used_entered_price_exists" in fd["flags"]
    pos = {"company_id": 1, "kind": "equity", "invested": 1000, "ownership_fraction": 0.01}
    out = c.post("/positions/mark", json={"as_of": "2026-06-01", "positions": [pos]}).json()
    assert any("were not used" in n for n in out["notes"])
    sim = c.post(
        "/simulations", json={"company_id": 1, "horizon_months": 6, "as_of": "2026-06-01"}
    ).json()
    assert any("were not used" in n for n in sim["notes"])
