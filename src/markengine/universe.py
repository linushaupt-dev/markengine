"""Form D universe counts for a window of filing dates (gate 1).

Everything here is counted from rows already ingested from real filings. The early stage
thresholds are reporting heuristics chosen for this report, not model parameters.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, timedelta

from markengine import inference
from markengine.config import Config

EARLY_MAX_SOLD = 5_000_000.0
EARLY_MAX_INVESTORS = 25
EARLY_MAX_COMPANY_AGE_YEARS = 3
CHECK_WINDOW_DAYS = 180


@dataclass
class UniverseReport:
    since: date
    until: date
    filings_total: int = 0
    filings_by_type: Counter[str] = field(default_factory=Counter)
    filings_operating: int = 0
    filings_non_operating: int = 0
    non_operating_reasons: Counter[str] = field(default_factory=Counter)
    rounds_total: int = 0
    rounds_operating: int = 0
    rounds_non_operating: int = 0
    op_sold_positive: int = 0
    op_sold_zero_or_missing: int = 0
    op_sold_flagged: int = 0
    small_amount: int = 0
    few_investors: int = 0
    recent_incorporation: int = 0
    unknown_incorporation: int = 0
    early_stage: int = 0
    early_stage_by_instrument: Counter[str] = field(default_factory=Counter)
    inferable: int = 0
    labeled_rows: int = 0
    checkable: int = 0
    formc_overlap: int = 0

    @property
    def check_possible(self) -> bool:
        return self.labeled_rows > 0

    def render(self) -> str:
        max_age = EARLY_MAX_COMPANY_AGE_YEARS
        min_year = self.until.year - max_age
        lines = [
            f"# Form D universe, filings dated {self.since} to {self.until}",
            "",
            "Counts come from filings ingested from EDGAR. Nothing here is estimated.",
            "",
            "## Filings",
            "",
            f"* Total Form D and D/A filings: {self.filings_total} "
            + "("
            + ", ".join(f"{k}={v}" for k, v in sorted(self.filings_by_type.items()))
            + ")",
            f"* Operating company candidates: {self.filings_operating}",
            f"* Pooled funds and other non operating issuers: {self.filings_non_operating}",
        ]
        for reason, n in self.non_operating_reasons.most_common():
            lines.append(f"  * {reason}: {n}")
        lines += [
            "",
            "## Rounds (one per offering, amendments merged, latest filing in the window)",
            "",
            f"* Rounds: {self.rounds_total} "
            f"(operating {self.rounds_operating}, non operating {self.rounds_non_operating})",
            f"* Operating rounds with a usable amount sold (above zero): {self.op_sold_positive}",
            f"* Operating rounds with zero or no amount sold: {self.op_sold_zero_or_missing}",
            f"* Operating rounds whose amount is flagged indefinite or unparseable: "
            f"{self.op_sold_flagged}",
            "",
            "## Early stage looking rounds",
            "",
            "Heuristic, for this report only. A round looks early stage when it is an "
            "operating candidate and all three hold:",
            f"* amount sold above 0 and at most ${EARLY_MAX_SOLD:,.0f}: {self.small_amount}",
            f"* 1 to {EARLY_MAX_INVESTORS} investors: {self.few_investors}",
            f"* incorporated in {min_year} or later (year of incorporation as filed): "
            f"{self.recent_incorporation} ({self.unknown_incorporation} operating rounds have "
            "no year of incorporation and count as not recent)",
            f"* **All three: {self.early_stage}** of {self.rounds_operating} operating rounds",
        ]
        if self.early_stage_by_instrument:
            lines.append(
                "  * instrument hint among these: "
                + ", ".join(f"{k}={v}" for k, v in sorted(self.early_stage_by_instrument.items()))
            )
        lines += [
            "",
            "## Can the Form D valuation inference be checked against a known price?",
            "",
            f"* Operating rounds the inference rule can price (equity offered, amount sold above "
            f"zero, no SAFE or convertible hint, bucket found): {self.inferable}",
            f"* Rows in labeled_rounds (sourced prices): {self.labeled_rows}",
            f"* Inferable rounds with a labeled round for the same company within "
            f"{CHECK_WINDOW_DAYS} days: {self.checkable}",
            f"* Inferable rounds whose issuer also has a Form C candidate: {self.formc_overlap} "
            "(Form C carries no valuation, so this only shows where a person could look)",
            "",
        ]
        if not self.check_possible:
            lines.append(
                "**The inference cannot be checked yet.** There are no sourced prices, so the "
                "sold fractions in config/model.yaml remain unvalidated assumptions."
            )
        elif self.checkable == 0:
            lines.append(
                "**The inference cannot be checked on this week.** Labeled prices exist but none "
                "is for a company with a Form D round in the window."
            )
        else:
            lines.append(
                f"The inference can be checked for {self.checkable} of {self.inferable} "
                "inferable rounds."
            )
        return "\n".join(lines) + "\n"


def _checkable(
    conn: sqlite3.Connection, company_id: int, round_date: str | None
) -> bool:
    if round_date is None:
        return False
    d = date.fromisoformat(round_date)
    lo = (d - timedelta(days=CHECK_WINDOW_DAYS)).isoformat()
    hi = (d + timedelta(days=CHECK_WINDOW_DAYS)).isoformat()
    row = conn.execute(
        "SELECT 1 FROM labeled_rounds WHERE company_id = ? AND round_date BETWEEN ? AND ? "
        "LIMIT 1",
        (company_id, lo, hi),
    ).fetchone()
    return row is not None


def build_report(
    conn: sqlite3.Connection,
    config: Config,
    since: date,
    until: date,
    formc_ciks: set[str] | None = None,
) -> UniverseReport:
    rep = UniverseReport(since, until)
    lo, hi = since.isoformat(), until.isoformat()
    for r in conn.execute(
        "SELECT submission_type, is_operating_candidate AS op, non_operating_reason AS why "
        "FROM filings WHERE filing_date BETWEEN ? AND ?",
        (lo, hi),
    ):
        rep.filings_total += 1
        rep.filings_by_type[r["submission_type"]] += 1
        if r["op"]:
            rep.filings_operating += 1
        else:
            rep.filings_non_operating += 1
            rep.non_operating_reasons[r["why"] or "unspecified"] += 1

    min_year = until.year - EARLY_MAX_COMPANY_AGE_YEARS
    rows = conn.execute(
        "SELECT r.company_id, r.round_date, r.amount_sold, r.amount_sold_flag, "
        "r.investors_count, r.instrument_hint, r.is_operating_candidate AS op, "
        "c.year_of_inc, c.cik, f.security_types "
        "FROM rounds r JOIN filings f ON f.accession = r.latest_accession "
        "JOIN companies c ON c.id = r.company_id "
        "WHERE f.filing_date BETWEEN ? AND ?",
        (lo, hi),
    ).fetchall()
    for r in rows:
        rep.rounds_total += 1
        if not r["op"]:
            rep.rounds_non_operating += 1
            continue
        rep.rounds_operating += 1
        sold = None if r["amount_sold"] is None else float(r["amount_sold"])
        positive = sold is not None and sold > 0
        if r["amount_sold_flag"]:
            rep.op_sold_flagged += 1
        elif positive:
            rep.op_sold_positive += 1
        else:
            rep.op_sold_zero_or_missing += 1
        small = positive and sold is not None and sold <= EARLY_MAX_SOLD
        few = r["investors_count"] is not None and 1 <= r["investors_count"] <= EARLY_MAX_INVESTORS
        year = r["year_of_inc"]
        recent = year is not None and year >= min_year
        rep.small_amount += 1 if small else 0
        rep.few_investors += 1 if few else 0
        rep.recent_incorporation += 1 if recent else 0
        rep.unknown_incorporation += 1 if year is None else 0
        if small and few and recent:
            rep.early_stage += 1
            rep.early_stage_by_instrument[r["instrument_hint"]] += 1
        value = inference.infer_post_money(sold, config.inference_buckets)
        equity = "equity" in (r["security_types"] or "").split(",")
        if value is not None and equity and r["instrument_hint"] == "unknown":
            rep.inferable += 1
            if _checkable(conn, r["company_id"], r["round_date"]):
                rep.checkable += 1
            if formc_ciks and r["cik"] in formc_ciks:
                rep.formc_overlap += 1
    rep.labeled_rows = int(conn.execute("SELECT COUNT(*) FROM labeled_rounds").fetchone()[0])
    return rep
