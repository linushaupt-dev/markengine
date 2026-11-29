"""Ingest Form D filings into SQLite."""

from __future__ import annotations

import sqlite3
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date

import httpx

from markengine import entities, formd, storage
from markengine.sec_client import SecClient, SecFetchError


@dataclass
class IngestStats:
    listed: int = 0
    fetched: int = 0
    skipped_existing: int = 0
    chain_fetched: int = 0
    rounds: int = 0
    errors: list[str] = field(default_factory=list)


def _store(conn: sqlite3.Connection, f: formd.FormD) -> None:
    company_id = entities.get_or_create_company(
        conn, f.cik, f.entity_name, f.previous_names, f.state, f.entity_type, f.year_of_inc
    )
    storage.upsert_filing(conn, f, company_id)


def _fetch_and_store(
    conn: sqlite3.Connection, client: SecClient, entry: formd.IndexEntry, stats: IngestStats
) -> bool:
    try:
        parsed = formd.fetch_form_d(client, entry)
    except (SecFetchError, ET.ParseError, httpx.HTTPError) as exc:
        stats.errors.append(f"{entry.accession}: {exc}")
        return False
    _store(conn, parsed)
    return True


def _complete_chains(conn: sqlite3.Connection, client: SecClient, stats: IngestStats) -> None:
    """Fetch amendment predecessors that fall outside the requested window."""
    attempted: set[str] = set()
    while True:
        rows = conn.execute(
            "SELECT DISTINCT f.previous_accession AS prev, f.cik AS cik FROM filings f "
            "WHERE f.previous_accession IS NOT NULL "
            "AND f.previous_accession NOT IN (SELECT accession FROM filings)"
        ).fetchall()
        todo = [r for r in rows if r["prev"] not in attempted]
        if not todo:
            return
        for r in todo:
            attempted.add(r["prev"])
            entry = formd.IndexEntry("D", "", r["cik"], date.min, r["prev"])
            # filing date is unknown from the chain alone, so lag stays null
            try:
                parsed = formd.fetch_form_d(client, entry)
            except (SecFetchError, ET.ParseError, httpx.HTTPError) as exc:
                stats.errors.append(f"chain {r['prev']}: {exc}")
                continue
            parsed.filing_date = None
            parsed.filing_lag_days = None
            _store(conn, parsed)
            stats.chain_fetched += 1
        conn.commit()


def ingest_formd(
    conn: sqlite3.Connection,
    client: SecClient,
    since: date,
    until: date,
    cik: str | None = None,
    follow_chains: bool = True,
) -> IngestStats:
    stats = IngestStats()
    if cik:
        entries = [
            e for e in formd.submissions_form_d(client, cik) if since <= e.date_filed <= until
        ]
    else:
        entries = formd.entries_between(client, since, until)
    stats.listed = len(entries)
    existing = {r[0] for r in conn.execute("SELECT accession FROM filings")}
    for i, entry in enumerate(entries, 1):
        if entry.accession in existing:
            stats.skipped_existing += 1
            continue
        if _fetch_and_store(conn, client, entry, stats):
            stats.fetched += 1
        if i % 50 == 0:
            conn.commit()
    conn.commit()
    if follow_chains:
        _complete_chains(conn, client, stats)
    stats.rounds = storage.rebuild_rounds(conn)
    return stats


def operating_split(conn: sqlite3.Connection, filed_on: date) -> dict[str, int]:
    """Operating candidates versus funds and other non operating issuers for one index day."""
    rows = conn.execute(
        "SELECT is_operating_candidate AS op, COUNT(*) AS n FROM filings "
        "WHERE filing_date = ? GROUP BY is_operating_candidate",
        (filed_on.isoformat(),),
    ).fetchall()
    counts = {int(r["op"]): int(r["n"]) for r in rows}
    return {
        "operating_candidates": counts.get(1, 0),
        "non_operating": counts.get(0, 0),
        "total": counts.get(1, 0) + counts.get(0, 0),
    }
