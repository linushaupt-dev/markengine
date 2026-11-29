"""Labeled rounds CSV: template, validation, loader and counts report.

No labeled data ships with this project. Rows must carry a source_url. Rows marked
SYNTHETIC are accepted only when a test passes allow_synthetic=True.
"""

from __future__ import annotations

import csv
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

from markengine.config import Config

COLUMNS = (
    "company_id",
    "round_date",
    "instrument",
    "amount",
    "cap_or_pre_money",
    "source_url",
    "notes",
    "stage",
    "sector",
)
REQUIRED = ("company_id", "round_date", "instrument", "amount", "cap_or_pre_money", "source_url")
INSTRUMENTS = ("safe", "priced")
SYNTHETIC_MARK = "SYNTHETIC"


@dataclass
class LoadReport:
    rows_read: int = 0
    loaded: int = 0
    rejected: list[tuple[int, str]] = field(default_factory=list)
    by_stage: Counter[str] = field(default_factory=Counter)
    by_sector: Counter[str] = field(default_factory=Counter)
    by_instrument: Counter[str] = field(default_factory=Counter)
    companies_with_two_plus: int = 0

    def render(self, loaded_label: str = "rows loaded") -> str:
        lines = [
            f"rows read: {self.rows_read}",
            f"{loaded_label}: {self.loaded}",
            f"rows rejected: {len(self.rejected)}",
            f"companies with two or more labeled rounds: {self.companies_with_two_plus}",
            "rows per stage: " + _fmt(self.by_stage),
            "rows per sector: " + _fmt(self.by_sector),
            "rows per instrument: " + _fmt(self.by_instrument),
        ]
        lines += [f"  line {n}: {why}" for n, why in self.rejected]
        return "\n".join(lines)


def _fmt(counter: Counter[str]) -> str:
    return ", ".join(f"{k}={v}" for k, v in sorted(counter.items())) or "none"


def write_template(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(COLUMNS)


def _money(raw: str, name: str) -> Decimal:
    try:
        value = Decimal(raw.replace(",", "").replace("$", "").strip())
    except InvalidOperation as exc:
        raise ValueError(f"{name} is not a number: {raw!r}") from exc
    if not value.is_finite() or value <= 0:
        raise ValueError(f"{name} must be positive: {raw!r}")
    return value


def validate_row(
    row: dict[str, str],
    config: Config,
    company_ids: set[int],
    allow_synthetic: bool,
    today: date,
) -> dict[str, object]:
    """Return a clean row or raise ValueError listing every problem found in the row."""
    problems: list[str] = []
    missing = [c for c in REQUIRED if not (row.get(c) or "").strip()]
    problems += [f"missing {c}" for c in missing]
    notes = (row.get("notes") or "").strip()
    synthetic = notes.upper().startswith(SYNTHETIC_MARK)
    if synthetic and not allow_synthetic:
        problems.append("synthetic rows are not allowed outside tests")
    company_id = _check_company(row, company_ids, missing, problems)
    round_date = _check_date(row, today, missing, problems)
    instrument = (row.get("instrument") or "").strip().lower()
    if "instrument" not in missing and instrument not in INSTRUMENTS:
        problems.append(f"instrument must be safe or priced: {row['instrument']!r}")
    amount = _check_money(row, "amount", missing, problems)
    value = _check_money(row, "cap_or_pre_money", missing, problems)
    url = (row.get("source_url") or "").strip()
    if url and not (
        url.startswith(("http://", "https://")) or (synthetic and url.startswith("synthetic://"))
    ):
        problems.append(f"source_url must be an http(s) link: {url!r}")
    stage = (row.get("stage") or "").strip().lower() or None
    if stage and stage not in config.stages:
        problems.append(f"unknown stage {stage!r}, allowed: {', '.join(config.stages)}")
    sector = (row.get("sector") or "").strip().lower() or None
    if sector and sector not in config.sectors:
        problems.append(f"unknown sector {sector!r}, allowed: {', '.join(config.sectors)}")
    if problems:
        raise ValueError("; ".join(problems))
    assert round_date is not None and amount is not None and value is not None
    return {
        "company_id": company_id,
        "round_date": round_date.isoformat(),
        "instrument": instrument,
        "amount": str(amount),
        "cap_or_pre_money": str(value),
        "source_url": url,
        "notes": notes or None,
        "stage": stage,
        "sector": sector,
    }


def _check_company(
    row: dict[str, str], company_ids: set[int], missing: list[str], problems: list[str]
) -> int | None:
    if "company_id" in missing:
        return None
    try:
        company_id = int(row["company_id"])
    except ValueError:
        problems.append(f"company_id is not an integer: {row['company_id']!r}")
        return None
    if company_id not in company_ids:
        problems.append(f"unknown company_id {company_id} (no such company in the database)")
    return company_id


def _check_date(
    row: dict[str, str], today: date, missing: list[str], problems: list[str]
) -> date | None:
    if "round_date" in missing:
        return None
    try:
        round_date = date.fromisoformat(row["round_date"].strip())
    except ValueError:
        problems.append(f"round_date must be YYYY-MM-DD: {row['round_date']!r}")
        return None
    if round_date > today:
        problems.append(f"round_date is in the future: {round_date}")
    return round_date


def _check_money(
    row: dict[str, str], name: str, missing: list[str], problems: list[str]
) -> Decimal | None:
    if name in missing:
        return None
    try:
        return _money(row[name], name)
    except ValueError as exc:
        problems.append(str(exc))
        return None


def validate_csv(
    conn: sqlite3.Connection,
    path: Path,
    config: Config,
    allow_synthetic: bool = False,
    today: date | None = None,
) -> tuple[list[dict[str, object]], LoadReport]:
    """Check every row of the CSV without writing anything."""
    today = today or date.today()
    company_ids = {int(r[0]) for r in conn.execute("SELECT id FROM companies")}
    report = LoadReport()
    clean: list[dict[str, object]] = []
    seen: dict[tuple[object, object, object], int] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            report.rejected.append((1, f"header is missing columns: {', '.join(missing)}"))
            return clean, report
        for line_no, row in enumerate(reader, start=2):
            report.rows_read += 1
            try:
                item = validate_row(row, config, company_ids, allow_synthetic, today)
            except ValueError as exc:
                report.rejected.append((line_no, str(exc)))
                continue
            key = (item["company_id"], item["round_date"], item["instrument"])
            if key in seen:
                report.rejected.append(
                    (line_no, f"duplicate of line {seen[key]} (same company, date and instrument)")
                )
                continue
            seen[key] = line_no
            clean.append(item)
    report.loaded = len(clean)
    for item in clean:
        report.by_stage[str(item["stage"] or "unlabeled")] += 1
        report.by_sector[str(item["sector"] or "unlabeled")] += 1
        report.by_instrument[str(item["instrument"])] += 1
    per_company = Counter(item["company_id"] for item in clean)
    report.companies_with_two_plus = sum(1 for n in per_company.values() if n >= 2)
    return clean, report


def load_labeled_csv(
    conn: sqlite3.Connection,
    path: Path,
    config: Config,
    allow_synthetic: bool = False,
    today: date | None = None,
) -> LoadReport:
    """Replace labeled_rounds with the valid rows of the CSV (the CSV is the source of truth)."""
    clean, report = validate_csv(conn, path, config, allow_synthetic, today)
    if report.rows_read == 0 and report.rejected:
        return report  # unusable header, leave the table alone
    conn.execute("DELETE FROM labeled_rounds")
    for item in clean:
        conn.execute(
            "INSERT INTO labeled_rounds (company_id, round_date, instrument, amount, "
            "cap_or_pre_money, stage, sector, source_url, notes) "
            "VALUES (:company_id, :round_date, :instrument, :amount, :cap_or_pre_money, "
            ":stage, :sector, :source_url, :notes)",
            item,
        )
    conn.commit()
    return report
