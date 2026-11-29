"""Form D universe report. Rows are constructed for the test and are not data."""

import sqlite3
from datetime import date

from markengine import entities, storage, universe
from markengine.config import load_config

SINCE, UNTIL = date(2026, 11, 2), date(2026, 11, 6)


def add(
    conn: sqlite3.Connection,
    n: int,
    *,
    sold: str | None = "500000",
    sold_flag: str | None = None,
    investors: int | None = 5,
    year: int | None = 2025,
    op: int = 1,
    reason: str | None = None,
    hint: str = "unknown",
    filed: str = "2026-11-04",
    form: str = "D",
    round_date: str = "2026-10-20",
    types: str = "equity",
) -> int:
    cid = entities.get_or_create_company(conn, f"{n:010d}", f"Co {n} Inc", year_of_inc=year)
    acc = f"0000000000-26-{n:06d}"
    conn.execute(
        "INSERT INTO filings (accession, company_id, cik, submission_type, filing_date, "
        "is_amendment, instrument_hint, is_operating_candidate, non_operating_reason, "
        "security_types) VALUES (?,?,?,?,?,0,?,?,?,?)",
        (acc, cid, f"{n:010d}", form, filed, hint, op, reason, types),
    )
    conn.execute(
        "INSERT INTO rounds (root_accession, company_id, latest_accession, round_date, n_filings, "
        "chain_complete, amount_sold, amount_sold_flag, investors_count, instrument_hint, "
        "is_operating_candidate) VALUES (?,?,?,?,1,1,?,?,?,?,?)",
        (acc, cid, acc, round_date, sold, sold_flag, investors, hint, op),
    )
    return cid


def report(conn: sqlite3.Connection, formc_ciks: set[str] | None = None):
    return universe.build_report(conn, load_config(), SINCE, UNTIL, formc_ciks)


def test_counts_split_operating_from_funds_and_early_stage() -> None:
    conn = storage.connect(":memory:")
    add(conn, 1)  # early stage
    add(conn, 2, sold="20000000")  # too big
    add(conn, 3, investors=80)  # too many investors
    add(conn, 4, year=2015)  # old company
    add(conn, 5, year=None)  # unknown incorporation counts as not recent
    add(conn, 6, sold="0")  # nothing sold
    add(conn, 7, sold=None, sold_flag="indefinite")
    add(conn, 8, op=0, reason="pooled_investment_fund_flag")
    add(conn, 9, op=0, reason="industry:Investing", form="D/A")
    add(conn, 10, filed="2026-10-01")  # outside the window
    rep = report(conn)
    assert rep.filings_total == 9
    assert (rep.filings_operating, rep.filings_non_operating) == (7, 2)
    assert rep.filings_by_type == {"D": 8, "D/A": 1}
    assert rep.non_operating_reasons["pooled_investment_fund_flag"] == 1
    assert rep.rounds_total == 9 and rep.rounds_operating == 7
    assert rep.op_sold_positive == 5 and rep.op_sold_zero_or_missing == 1
    assert rep.op_sold_flagged == 1
    assert rep.early_stage == 1
    assert rep.unknown_incorporation == 1
    assert rep.inferable == 5


def test_safe_hint_is_not_inferable_but_can_be_early_stage() -> None:
    conn = storage.connect(":memory:")
    add(conn, 1, hint="safe")
    rep = report(conn)
    assert rep.inferable == 0 and rep.early_stage == 1
    assert rep.early_stage_by_instrument == {"safe": 1}


def test_cannot_be_checked_without_labeled_rounds() -> None:
    conn = storage.connect(":memory:")
    add(conn, 1)
    rep = report(conn)
    assert rep.labeled_rows == 0 and rep.checkable == 0
    assert "cannot be checked yet" in rep.render()


def test_checkable_only_with_a_nearby_labeled_round_for_the_same_company() -> None:
    conn = storage.connect(":memory:")
    near = add(conn, 1, round_date="2026-10-20")
    far = add(conn, 2, round_date="2026-10-20")
    for cid, day in ((near, "2026-08-01"), (far, "2024-01-01")):
        conn.execute(
            "INSERT INTO labeled_rounds (company_id, round_date, instrument, amount, "
            "cap_or_pre_money, source_url) VALUES (?,?,?,?,?,?)",
            (cid, day, "safe", "1", "2", "https://example.com/x"),
        )
    rep = report(conn)
    assert rep.inferable == 2 and rep.checkable == 1
    assert "can be checked for 1 of 2" in rep.render()


def test_labeled_rows_but_no_overlap_is_reported_as_unchecked() -> None:
    conn = storage.connect(":memory:")
    add(conn, 1)
    other = entities.get_or_create_company(conn, "0000000099", "Other Inc")
    conn.execute(
        "INSERT INTO labeled_rounds (company_id, round_date, instrument, amount, "
        "cap_or_pre_money, source_url) VALUES (?,?,?,?,?,?)",
        (other, "2026-10-01", "safe", "1", "2", "https://example.com/x"),
    )
    rep = report(conn)
    assert rep.checkable == 0
    assert "cannot be checked on this week" in rep.render()


def test_formc_overlap_counts_by_cik() -> None:
    conn = storage.connect(":memory:")
    add(conn, 1)
    add(conn, 2)
    assert report(conn, {"0000000001"}).formc_overlap == 1


def test_debt_only_offering_is_not_inferable() -> None:
    conn = storage.connect(":memory:")
    add(conn, 1, types="debt")
    add(conn, 2)
    assert report(conn).inferable == 1
