"""Append only archive of marks, company events, and the job that scores old marks."""

from __future__ import annotations

import json
import math
import sqlite3
import statistics
from dataclasses import dataclass
from datetime import UTC, date, datetime

from markengine.schemas import EvidenceItem


def record_mark(
    conn: sqlite3.Connection,
    *,
    company_id: int,
    valuation_date: date,
    model_version: str,
    value: float,
    low: float,
    high: float,
    grade: str,
    inputs: dict[str, object],
    evidence: list[EvidenceItem],
    created_at: datetime | None = None,
) -> int:
    """Insert a mark and return its id. A mark identical to the latest one for the same
    company and valuation date is not stored twice, so repeated reads do not flood the log."""
    inputs_json = json.dumps(inputs, sort_keys=True, default=str)
    evidence_json = json.dumps([e.model_dump(mode="json") for e in evidence], sort_keys=True)
    last = conn.execute(
        "SELECT * FROM marks WHERE company_id = ? ORDER BY id DESC LIMIT 1", (company_id,)
    ).fetchone()
    if (
        last is not None
        and last["as_of"] == valuation_date.isoformat()
        and last["model_version"] == model_version
        and (last["value"], last["low"], last["high"], last["grade"]) == (value, low, high, grade)
        and last["inputs_json"] == inputs_json
        and last["evidence_json"] == evidence_json
    ):
        return int(last["id"])
    cur = conn.execute(
        "INSERT INTO marks (company_id, created_at, as_of, model_version, value, low, high, "
        "grade, inputs_json, evidence_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (
            company_id,
            (created_at or datetime.now(UTC)).isoformat(),
            valuation_date.isoformat(),
            model_version,
            value,
            low,
            high,
            grade,
            inputs_json,
            evidence_json,
        ),
    )
    conn.commit()
    return int(cur.lastrowid or 0)


def add_event(
    conn: sqlite3.Connection,
    company_id: int,
    kind: str,
    event_date: date,
    source_url: str,
    price: float | None = None,
) -> int:
    if not source_url.startswith(("http://", "https://")):
        raise ValueError("source_url must be an http(s) link")
    if kind == "acquisition" and (price is None or price <= 0):
        raise ValueError("an acquisition needs a positive price")
    cur = conn.execute(
        "INSERT INTO company_events (company_id, kind, event_date, price, source_url) "
        "VALUES (?,?,?,?,?)",
        (company_id, kind, event_date.isoformat(), price, source_url),
    )
    conn.commit()
    return int(cur.lastrowid or 0)


def latest_event(conn: sqlite3.Connection, company_id: int, as_of: date) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM company_events WHERE company_id = ? AND event_date <= ? "
        "ORDER BY event_date DESC, id DESC LIMIT 1",
        (company_id, as_of.isoformat()),
    ).fetchone()


@dataclass(frozen=True)
class ScoreSummary:
    newly_scored: int
    waiting_for_new_round: int
    skipped_overridden: int


def score_marks(conn: sqlite3.Connection, now: datetime | None = None) -> ScoreSummary:
    """Score every unscored mark against the company's first labeled round dated after the
    mark's valuation date. The actual is the stored cap_or_pre_money, the same target the
    backtest uses. Marks overridden by a shutdown or acquisition are not scored."""
    now = now or datetime.now(UTC)
    unscored = conn.execute(
        "SELECT * FROM marks WHERE id NOT IN (SELECT mark_id FROM mark_scores) ORDER BY id"
    ).fetchall()
    scored = waiting = skipped = 0
    for m in unscored:
        inputs = json.loads(m["inputs_json"])
        if inputs.get("override") or m["value"] <= 0:
            skipped += 1
            continue
        nxt = conn.execute(
            "SELECT * FROM labeled_rounds WHERE company_id = ? AND round_date > ? "
            "ORDER BY round_date, id LIMIT 1",
            (m["company_id"], m["as_of"]),
        ).fetchone()
        if nxt is None:
            waiting += 1
            continue
        actual = float(nxt["cap_or_pre_money"])
        conn.execute(
            "INSERT INTO mark_scores (mark_id, scored_at, round_date, round_instrument, "
            "actual_value, mark_value, abs_log_error, within_range) VALUES (?,?,?,?,?,?,?,?)",
            (
                m["id"],
                now.isoformat(),
                nxt["round_date"],
                nxt["instrument"],
                actual,
                m["value"],
                abs(math.log(m["value"] / actual)),
                int(m["low"] <= actual <= m["high"]),
            ),
        )
        scored += 1
    conn.commit()
    return ScoreSummary(scored, waiting, skipped)


def score_report(conn: sqlite3.Connection) -> dict[str, object]:
    rows = conn.execute("SELECT abs_log_error, within_range FROM mark_scores").fetchall()
    if not rows:
        return {"n": 0, "median_abs_log_error": None, "coverage": None}
    return {
        "n": len(rows),
        "median_abs_log_error": statistics.median(r["abs_log_error"] for r in rows),
        "coverage": sum(r["within_range"] for r in rows) / len(rows),
    }
