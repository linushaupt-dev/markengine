"""Group Form C candidates by company with the existing entity resolution.

A company can be scored only if it has two or more rounds that each carry a valuation.
Candidates carry no valuation, so the counts here are an upper bound on what a person could
price by hand, not a count of scoreable companies.
"""

from __future__ import annotations

import csv
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from markengine import entities

ACCEPT_METHODS = frozenset({"cik", "alias", "normalized"})
LINK_COLUMNS = (
    "company_id",
    "company_name",
    "cik",
    "n_formc_rounds",
    "n_formc_eligible",
    "n_formd_rounds",
    "n_total_rounds",
    "match_methods",
    "min_confidence",
    "first_round",
    "last_round",
    "needs_review",
)
ELIGIBLE = frozenset({"safe", "priced"})


@dataclass
class CompanyLink:
    company_id: int
    company_name: str
    cik: str
    formc_dates: list[str] = field(default_factory=list)
    formc_eligible: int = 0
    formd_rounds: int = 0
    methods: set[str] = field(default_factory=set)
    min_confidence: float = 1.0
    needs_review: bool = False

    @property
    def n_formc(self) -> int:
        return len(self.formc_dates)

    @property
    def n_total(self) -> int:
        return self.n_formc + self.formd_rounds


@dataclass
class LinkReport:
    candidates: int = 0
    companies: int = 0
    created: int = 0
    matched_existing: int = 0
    low_confidence_links: int = 0
    links: list[CompanyLink] = field(default_factory=list)

    @property
    def two_plus_formc(self) -> list[CompanyLink]:
        return [c for c in self.links if c.n_formc >= 2]

    @property
    def two_plus_formc_eligible(self) -> list[CompanyLink]:
        return [c for c in self.links if c.formc_eligible >= 2]

    @property
    def two_plus_total(self) -> list[CompanyLink]:
        return [c for c in self.links if c.n_total >= 2]

    def render(self, limit: int = 15) -> str:
        lines = [
            f"candidate rounds read: {self.candidates}",
            f"distinct companies: {self.companies} "
            f"(matched to an existing record: {self.matched_existing}, newly created: "
            f"{self.created}, linked below full confidence: {self.low_confidence_links})",
            f"companies with two or more Form C candidate rounds: {len(self.two_plus_formc)}",
            f"  of those, with two or more rounds that are safe or priced: "
            f"{len(self.two_plus_formc_eligible)}",
            f"companies with two or more rounds counting Form D rounds already in the "
            f"database: {len(self.two_plus_total)}",
            "None of these rounds has a valuation yet. A company is scoreable only after a "
            "person adds a sourced cap or pre money to two or more of its rounds.",
        ]
        shown = sorted(self.two_plus_formc, key=lambda c: (-c.n_formc, c.company_name.lower()))
        for c in shown[:limit]:
            flag = "  REVIEW LINK" if c.needs_review else ""
            lines.append(
                f"  {c.company_id:>5} {c.company_name[:44]:<44} formc={c.n_formc} "
                f"eligible={c.formc_eligible} formd={c.formd_rounds}{flag}"
            )
        if len(shown) > limit:
            lines.append(f"  ... {len(shown) - limit} more in the output file")
        return "\n".join(lines)


def _formd_round_count(conn: sqlite3.Connection, company_id: int) -> int:
    row = conn.execute(
        "SELECT COUNT(*) FROM rounds WHERE company_id = ? AND is_operating_candidate = 1 "
        "AND amount_sold IS NOT NULL AND CAST(amount_sold AS REAL) > 0",
        (company_id,),
    ).fetchone()
    return int(row[0])


def link_candidates(conn: sqlite3.Connection, rows: list[dict[str, str]]) -> LinkReport:
    """Resolve each candidate to a company, creating a record by CIK when none matches.

    Only a CIK, alias or unique normalized name match is trusted. A fuzzy match is never
    followed, because a wrong merge would pool two companies' rounds.
    """
    report = LinkReport(candidates=len(rows))
    by_company: dict[int, CompanyLink] = {}
    for row in rows:
        name, cik = row["company_name"], row["cik"]
        match = entities.resolve(conn, name, cik)
        if match.company_id is not None and match.method in ACCEPT_METHODS:
            company_id = match.company_id
            confidence, method = match.confidence, match.method
            if company_id not in by_company:
                report.matched_existing += 1
        else:
            existing = conn.execute(
                "SELECT id FROM companies WHERE cik = ?", (cik.zfill(10),)
            ).fetchone()
            company_id = entities.get_or_create_company(conn, cik, name)
            confidence, method = 1.0, "cik"
            if existing is None and company_id not in by_company:
                report.created += 1
        link = by_company.get(company_id)
        if link is None:
            record = conn.execute(
                "SELECT name, cik FROM companies WHERE id = ?", (company_id,)
            ).fetchone()
            link = CompanyLink(
                company_id,
                record["name"],
                record["cik"],
                formd_rounds=_formd_round_count(conn, company_id),
            )
            by_company[company_id] = link
        link.formc_dates.append(row["first_filing_date"])
        link.formc_eligible += 1 if row.get("labeled_instrument") in ELIGIBLE else 0
        link.methods.add(method)
        link.min_confidence = min(link.min_confidence, confidence)
        if confidence < 1.0:
            link.needs_review = True
    conn.commit()
    report.links = sorted(by_company.values(), key=lambda c: c.company_id)
    report.companies = len(report.links)
    report.low_confidence_links = sum(1 for c in report.links if c.needs_review)
    return report


def write_links(path: Path, report: LinkReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LINK_COLUMNS)
        writer.writeheader()
        for c in sorted(report.links, key=lambda c: (-c.n_total, c.company_name.lower())):
            dates = sorted(c.formc_dates)
            writer.writerow(
                {
                    "company_id": c.company_id,
                    "company_name": c.company_name,
                    "cik": c.cik,
                    "n_formc_rounds": c.n_formc,
                    "n_formc_eligible": c.formc_eligible,
                    "n_formd_rounds": c.formd_rounds,
                    "n_total_rounds": c.n_total,
                    "match_methods": ",".join(sorted(c.methods)),
                    "min_confidence": f"{c.min_confidence:.2f}",
                    "first_round": dates[0] if dates else "",
                    "last_round": dates[-1] if dates else "",
                    "needs_review": "yes" if c.needs_review else "",
                }
            )
