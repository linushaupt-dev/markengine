"""SQLite storage. No global state: callers open a connection and pass it around."""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

from markengine.formd import FormD

SCHEMA = """
CREATE TABLE IF NOT EXISTS companies (
    id INTEGER PRIMARY KEY,
    cik TEXT UNIQUE,
    name TEXT NOT NULL,
    normalized_name TEXT NOT NULL,
    state TEXT,
    entity_type TEXT,
    year_of_inc INTEGER,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_companies_norm ON companies(normalized_name);

CREATE TABLE IF NOT EXISTS company_aliases (
    id INTEGER PRIMARY KEY,
    alias_normalized TEXT NOT NULL,
    company_id INTEGER NOT NULL REFERENCES companies(id),
    source TEXT NOT NULL DEFAULT 'manual',
    UNIQUE(alias_normalized, company_id)
);

CREATE TABLE IF NOT EXISTS filings (
    accession TEXT PRIMARY KEY,
    company_id INTEGER NOT NULL REFERENCES companies(id),
    cik TEXT NOT NULL,
    submission_type TEXT NOT NULL,
    filing_date TEXT,
    is_amendment INTEGER NOT NULL,
    previous_accession TEXT,
    date_first_sale TEXT,
    first_sale_yet_to_occur INTEGER NOT NULL DEFAULT 0,
    filing_lag_days INTEGER,
    industry_group TEXT,
    revenue_range TEXT,
    exemptions TEXT,
    security_types TEXT,
    other_security_description TEXT,
    total_offering_amount TEXT,
    total_offering_flag TEXT,
    total_amount_sold TEXT,
    total_sold_flag TEXT,
    total_remaining TEXT,
    total_remaining_flag TEXT,
    investors_count INTEGER,
    has_non_accredited INTEGER,
    sales_commissions TEXT,
    finders_fees TEXT,
    instrument_hint TEXT NOT NULL DEFAULT 'unknown',
    is_operating_candidate INTEGER NOT NULL,
    non_operating_reason TEXT,
    source_url TEXT
);
CREATE INDEX IF NOT EXISTS idx_filings_prev ON filings(previous_accession);
CREATE INDEX IF NOT EXISTS idx_filings_company ON filings(company_id);

CREATE TABLE IF NOT EXISTS rounds (
    root_accession TEXT PRIMARY KEY,
    company_id INTEGER NOT NULL REFERENCES companies(id),
    latest_accession TEXT NOT NULL,
    round_date TEXT,
    filing_lag_days INTEGER,
    n_filings INTEGER NOT NULL,
    chain_complete INTEGER NOT NULL,
    amount_sold TEXT,
    amount_sold_flag TEXT,
    total_offering_amount TEXT,
    total_offering_flag TEXT,
    investors_count INTEGER,
    industry_group TEXT,
    instrument_hint TEXT NOT NULL DEFAULT 'unknown',
    is_operating_candidate INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_rounds_company ON rounds(company_id, round_date);

CREATE TABLE IF NOT EXISTS labeled_rounds (
    id INTEGER PRIMARY KEY,
    company_id INTEGER NOT NULL REFERENCES companies(id),
    round_date TEXT NOT NULL,
    instrument TEXT NOT NULL CHECK (instrument IN ('safe', 'priced')),
    amount TEXT NOT NULL,
    cap_or_pre_money TEXT NOT NULL,
    stage TEXT,
    sector TEXT,
    source_url TEXT NOT NULL,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS marks (
    id INTEGER PRIMARY KEY,
    company_id INTEGER NOT NULL REFERENCES companies(id),
    created_at TEXT NOT NULL,
    as_of TEXT NOT NULL,
    model_version TEXT NOT NULL,
    value REAL NOT NULL,
    low REAL NOT NULL,
    high REAL NOT NULL,
    grade TEXT NOT NULL,
    inputs_json TEXT NOT NULL,
    evidence_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS backtests (
    id INTEGER PRIMARY KEY,
    run_at TEXT NOT NULL,
    model TEXT NOT NULL,
    split_date TEXT,
    n_predictions INTEGER NOT NULL,
    median_abs_log_error REAL,
    share_within_25pct REAL,
    detail_json TEXT NOT NULL
);

-- Outcome of a past mark once the company's next labeled round is known. No foreign key to
-- labeled_rounds because that table is replaced on every load; the values are snapshotted.
CREATE TABLE IF NOT EXISTS mark_scores (
    id INTEGER PRIMARY KEY,
    mark_id INTEGER NOT NULL UNIQUE REFERENCES marks(id),
    scored_at TEXT NOT NULL,
    round_date TEXT NOT NULL,
    round_instrument TEXT NOT NULL,
    actual_value REAL NOT NULL,
    mark_value REAL NOT NULL,
    abs_log_error REAL NOT NULL,
    within_range INTEGER NOT NULL
);

-- User supplied shutdown and acquisition events. These override the model mark.
CREATE TABLE IF NOT EXISTS company_events (
    id INTEGER PRIMARY KEY,
    company_id INTEGER NOT NULL REFERENCES companies(id),
    kind TEXT NOT NULL CHECK (kind IN ('shutdown', 'acquisition')),
    event_date TEXT NOT NULL,
    price REAL,
    source_url TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (kind != 'acquisition' OR (price IS NOT NULL AND price > 0))
);

-- The archive is append only: rows can be added but never changed or removed.
CREATE TRIGGER IF NOT EXISTS marks_no_update BEFORE UPDATE ON marks
BEGIN SELECT RAISE(ABORT, 'marks is append only'); END;
CREATE TRIGGER IF NOT EXISTS marks_no_delete BEFORE DELETE ON marks
BEGIN SELECT RAISE(ABORT, 'marks is append only'); END;
CREATE TRIGGER IF NOT EXISTS mark_scores_no_update BEFORE UPDATE ON mark_scores
BEGIN SELECT RAISE(ABORT, 'mark_scores is append only'); END;
CREATE TRIGGER IF NOT EXISTS mark_scores_no_delete BEFORE DELETE ON mark_scores
BEGIN SELECT RAISE(ABORT, 'mark_scores is append only'); END;
CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON company_events
BEGIN SELECT RAISE(ABORT, 'company_events is append only'); END;
CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON company_events
BEGIN SELECT RAISE(ABORT, 'company_events is append only'); END;
"""


def connect(path: Path | str) -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def _s(value: object) -> str | None:
    return None if value is None else str(value)


def upsert_filing(conn: sqlite3.Connection, f: FormD, company_id: int) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO filings (
            accession, company_id, cik, submission_type, filing_date, is_amendment,
            previous_accession, date_first_sale, first_sale_yet_to_occur, filing_lag_days,
            industry_group, revenue_range, exemptions, security_types,
            other_security_description, total_offering_amount, total_offering_flag,
            total_amount_sold, total_sold_flag, total_remaining, total_remaining_flag,
            investors_count, has_non_accredited, sales_commissions, finders_fees,
            instrument_hint, is_operating_candidate, non_operating_reason, source_url
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            f.accession,
            company_id,
            f.cik,
            f.submission_type,
            _s(f.filing_date),
            int(f.is_amendment),
            f.previous_accession,
            _s(f.date_first_sale),
            int(f.first_sale_yet_to_occur),
            f.filing_lag_days,
            f.industry_group,
            f.revenue_range,
            ",".join(f.exemptions),
            ",".join(f.security_types),
            f.other_security_description,
            _s(f.total_offering_amount),
            f.total_offering_flag,
            _s(f.total_amount_sold),
            f.total_sold_flag,
            _s(f.total_remaining),
            f.total_remaining_flag,
            f.investors_count,
            None if f.has_non_accredited is None else int(f.has_non_accredited),
            _s(f.sales_commissions),
            _s(f.finders_fees),
            f.instrument_hint,
            int(f.is_operating_candidate),
            f.non_operating_reason,
            f.source_url,
        ),
    )


def derive_rounds(rows: list[sqlite3.Row]) -> list[dict[str, object]]:
    """One round per amendment chain among the given filings. The latest amendment wins;
    two separate new D filings are two rounds."""
    by_acc = {r["accession"]: r for r in rows}

    def root_of(acc: str) -> tuple[str, bool]:
        seen: set[str] = set()
        cur = acc
        while True:
            prev = by_acc[cur]["previous_accession"]
            if not prev:
                return cur, True
            if prev not in by_acc or prev in seen:
                return cur, False
            seen.add(cur)
            cur = prev

    chains: dict[str, list[sqlite3.Row]] = {}
    complete: dict[str, bool] = {}
    for r in rows:
        root, ok = root_of(r["accession"])
        chains.setdefault(root, []).append(r)
        complete[root] = ok

    out: list[dict[str, object]] = []
    for root, members in chains.items():
        members.sort(key=lambda r: (r["filing_date"] or "", r["accession"]))
        latest = members[-1]
        root_row = by_acc[root]
        out.append(
            {
                "root_accession": root,
                "company_id": latest["company_id"],
                "latest_accession": latest["accession"],
                "round_date": latest["date_first_sale"] or root_row["date_first_sale"],
                "filing_lag_days": root_row["filing_lag_days"],
                "n_filings": len(members),
                "chain_complete": int(complete[root]),
                "amount_sold": latest["total_amount_sold"],
                "amount_sold_flag": latest["total_sold_flag"],
                "total_offering_amount": latest["total_offering_amount"],
                "total_offering_flag": latest["total_offering_flag"],
                "investors_count": latest["investors_count"],
                "industry_group": latest["industry_group"],
                "instrument_hint": latest["instrument_hint"],
                "is_operating_candidate": latest["is_operating_candidate"],
                "security_types": latest["security_types"],
                "source_url": latest["source_url"],
                "reason": latest["non_operating_reason"],
            }
        )
    return out


def rounds_as_of(conn: sqlite3.Connection, company_id: int, as_of: date) -> list[dict[str, object]]:
    """Rounds as they could be known on as_of: only filings filed on or before that date.
    An earlier filing fetched only to complete an amendment chain has no filing date. It
    counts as public once a later filing that names it is public. Newest round first."""
    rows = conn.execute("SELECT * FROM filings WHERE company_id = ?", (company_id,)).fetchall()
    by_acc = {r["accession"]: r for r in rows}
    known: dict[str, sqlite3.Row] = {}
    for r in rows:
        if r["filing_date"] and r["filing_date"] <= as_of.isoformat():
            cur = r
            while cur is not None and cur["accession"] not in known:
                known[cur["accession"]] = cur
                prev = by_acc.get(cur["previous_accession"] or "")
                cur = prev if prev is not None and not prev["filing_date"] else None
    cutoff = as_of.isoformat()
    out = [
        d for d in derive_rounds(list(known.values()))
        if d["round_date"] and str(d["round_date"]) <= cutoff
    ]
    out.sort(key=lambda d: (str(d["round_date"]), str(d["root_accession"])), reverse=True)
    return out


ROUND_COLUMNS = (
    "root_accession", "company_id", "latest_accession", "round_date", "filing_lag_days",
    "n_filings", "chain_complete", "amount_sold", "amount_sold_flag", "total_offering_amount",
    "total_offering_flag", "investors_count", "industry_group", "instrument_hint",
    "is_operating_candidate",
)


def rebuild_rounds(conn: sqlite3.Connection) -> int:
    """Rebuild the rounds table from every stored filing. Returns the number of rounds.
    The table is the latest view; point in time reads use rounds_as_of."""
    derived = derive_rounds(conn.execute("SELECT * FROM filings").fetchall())
    conn.execute("DELETE FROM rounds")
    sql = (
        f"INSERT INTO rounds ({', '.join(ROUND_COLUMNS)}) "
        f"VALUES ({', '.join('?' * len(ROUND_COLUMNS))})"
    )
    for d in derived:
        conn.execute(sql, tuple(d[c] for c in ROUND_COLUMNS))
    conn.commit()
    return len(derived)
