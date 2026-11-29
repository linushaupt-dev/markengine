"""Link issuer names to company records: CIK, alias table, normalized name, fuzzy."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from difflib import SequenceMatcher

SUFFIXES = frozenset(
    {
        "inc", "incorporated", "corp", "corporation", "co", "company", "llc", "lp", "llp",
        "ltd", "limited", "plc", "pbc", "holdings", "holding", "the",
    }
)  # fmt: skip
FUZZY_THRESHOLD = 0.90


def normalize_name(name: str) -> str:
    text = re.sub(r"[^a-z0-9 ]+", " ", name.lower().replace("&", " and "))
    tokens = [t for t in text.split() if t not in SUFFIXES]
    return " ".join(tokens)


@dataclass(frozen=True)
class Match:
    company_id: int | None
    confidence: float
    method: str  # cik, alias, normalized, fuzzy, none


def add_alias(
    conn: sqlite3.Connection, company_id: int, alias: str, source: str = "manual"
) -> None:
    norm = normalize_name(alias)
    if norm:
        conn.execute(
            "INSERT OR IGNORE INTO company_aliases (alias_normalized, company_id, source) "
            "VALUES (?,?,?)",
            (norm, company_id, source),
        )


def resolve(conn: sqlite3.Connection, name: str, cik: str | None = None) -> Match:
    if cik:
        row = conn.execute("SELECT id FROM companies WHERE cik = ?", (cik.zfill(10),)).fetchone()
        if row:
            return Match(row["id"], 1.0, "cik")
    norm = normalize_name(name)
    if not norm:
        return Match(None, 0.0, "none")

    rows = conn.execute(
        "SELECT DISTINCT company_id FROM company_aliases WHERE alias_normalized = ?", (norm,)
    ).fetchall()
    if len(rows) == 1:
        return Match(rows[0]["company_id"], 0.95, "alias")

    rows = conn.execute("SELECT id FROM companies WHERE normalized_name = ?", (norm,)).fetchall()
    if len(rows) == 1:
        return Match(rows[0]["id"], 0.90, "normalized")
    if len(rows) > 1:
        return Match(None, 0.0, "none")  # ambiguous, never guess

    best_id, best_score, second = None, 0.0, 0.0
    candidates = conn.execute("SELECT id, normalized_name FROM companies").fetchall()
    candidates += [
        {"id": r["company_id"], "normalized_name": r["alias_normalized"]}
        for r in conn.execute("SELECT company_id, alias_normalized FROM company_aliases")
    ]
    for c in candidates:
        score = SequenceMatcher(None, norm, c["normalized_name"]).ratio()
        if score > best_score:
            best_id, best_score, second = c["id"], score, best_score
        elif score > second:
            second = score
    if best_id is not None and best_score >= FUZZY_THRESHOLD and best_score - second > 0.02:
        return Match(best_id, round(best_score * 0.8, 3), "fuzzy")
    return Match(None, 0.0, "none")


def get_or_create_company(
    conn: sqlite3.Connection,
    cik: str,
    name: str,
    previous_names: list[str] | None = None,
    state: str | None = None,
    entity_type: str | None = None,
    year_of_inc: int | None = None,
) -> int:
    """Companies are keyed by CIK. Previous names become aliases."""
    cik = cik.zfill(10)
    row = conn.execute("SELECT id FROM companies WHERE cik = ?", (cik,)).fetchone()
    if row:
        company_id = int(row["id"])
        conn.execute(
            "UPDATE companies SET name = ?, normalized_name = ?, "
            "state = COALESCE(?, state), entity_type = COALESCE(?, entity_type), "
            "year_of_inc = COALESCE(?, year_of_inc) WHERE id = ?",
            (name, normalize_name(name), state, entity_type, year_of_inc, company_id),
        )
    else:
        cur = conn.execute(
            "INSERT INTO companies (cik, name, normalized_name, state, entity_type, year_of_inc) "
            "VALUES (?,?,?,?,?,?)",
            (cik, name, normalize_name(name), state, entity_type, year_of_inc),
        )
        company_id = int(cur.lastrowid or 0)
    for prev in previous_names or []:
        add_alias(conn, company_id, prev, source="form_d_previous_name")
    return company_id
