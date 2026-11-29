"""Form C (Regulation Crowdfunding) discovery, parsing and candidate extraction.

Form C has no valuation field, so nothing here ever produces a labeled round. The output is a
review file that a person reads and prices by hand. Signer names, street addresses and the
free text compensation fields are never read, so they cannot reach any output.
"""

from __future__ import annotations

import csv
import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import httpx

from markengine.formd import ARCHIVES, IndexEntry, entries_between, parse_amount, primary_doc_url
from markengine.sec_client import SecClient, SecFetchError

OFFERING_FORMS = ("C", "C/A")
WITHDRAWAL_FORMS = ("C-W",)
UPDATE_FORMS = ("C-U",)
INDEX_FORMS = OFFERING_FORMS + WITHDRAWAL_FORMS + UPDATE_FORMS

SAFE_TOKEN_RE = re.compile(r"\bSAFEs?\b")  # upper case only, so "safe harbor" never matches
SAFE_PHRASE_RE = re.compile(r"simple agreements? for future equity", re.I)
CONVERTIBLE_RE = re.compile(r"\bconvertible\b", re.I)
EQUITY_RE = re.compile(r"\b(common|preferred|class [a-z]|series [a-z0-9]+|units?|shares?)\b", re.I)
REVENUE_RE = re.compile(r"revenue (participation|share|sharing)|profit (participation|share)", re.I)
VALUATION_RE = re.compile(r"[^.;]*(\bvaluation\b|\bcap\b)[^.;]*", re.I)

CANDIDATE_COLUMNS = (
    "company_name",
    "cik",
    "file_number",
    "accession",
    "form_type",
    "filing_date",
    "first_filing_date",
    "instrument",
    "labeled_instrument",
    "amount_target",
    "amount_max",
    "price_per_security",
    "cap_or_pre_money",
    "valuation_hint",
    "progress_note",
    "deadline",
    "n_filings",
    "in_window",
    "source_url",
    "review_decision",
    "review_notes",
)
CARRY_OVER = ("cap_or_pre_money", "review_decision", "review_notes")


@dataclass
class FormC:
    accession: str
    cik: str
    submission_type: str
    file_number: str | None
    issuer_name: str
    legal_form: str | None = None
    date_incorporation: date | None = None
    security_type: str | None = None
    security_other_desc: str | None = None
    num_securities: Decimal | None = None
    price: Decimal | None = None
    offering_amount: Decimal | None = None
    max_offering_amount: Decimal | None = None
    deadline: date | None = None
    price_method: str | None = None
    nature_of_amendment: str | None = None
    progress_update: str | None = None
    instrument: str = "unknown"
    valuation_hint: str | None = None


@dataclass(frozen=True)
class Listing:
    """One Form C family filing as listed by data.sec.gov submissions or the daily index."""

    form: str
    accession: str
    filing_date: date
    file_number: str | None


@dataclass
class Offering:
    """All filings that share one CIK and offering file number."""

    cik: str
    file_number: str | None
    filings: list[Listing]

    @property
    def offering_filings(self) -> list[Listing]:
        return sorted(
            (f for f in self.filings if f.form in OFFERING_FORMS),
            key=lambda f: (f.filing_date, f.accession),
        )

    @property
    def latest(self) -> Listing | None:
        chain = self.offering_filings
        return chain[-1] if chain else None

    @property
    def first(self) -> Listing | None:
        chain = self.offering_filings
        return chain[0] if chain else None

    @property
    def withdrawn(self) -> bool:
        first = self.first
        return bool(
            first
            and any(f.form in WITHDRAWAL_FORMS and f.filing_date >= first.filing_date
                    for f in self.filings)
        )  # fmt: skip

    @property
    def latest_update(self) -> Listing | None:
        updates = sorted(
            (f for f in self.filings if f.form in UPDATE_FORMS),
            key=lambda f: (f.filing_date, f.accession),
        )
        return updates[-1] if updates else None


@dataclass
class ExtractStats:
    issuers: int = 0
    offerings: int = 0
    withdrawn_excluded: int = 0
    candidates: int = 0
    no_submissions: int = 0
    errors: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ parsing


def _strip_ns(root: ET.Element) -> None:
    for el in root.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]


def _text(root: ET.Element, path: str) -> str | None:
    node = root.find(path)
    if node is None or node.text is None:
        return None
    return node.text.strip() or None


def _first_text(root: ET.Element, tag: str) -> str | None:
    node = next(root.iter(tag), None)
    if node is None or node.text is None:
        return None
    return node.text.strip() or None


def parse_us_date(value: str | None) -> date | None:
    """Form C dates are MM-DD-YYYY."""
    if not value:
        return None
    try:
        return datetime.strptime(value.strip(), "%m-%d-%Y").date()
    except ValueError:
        return None


def classify_instrument(security_type: str | None, other_desc: str | None) -> str:
    """safe, convertible_note, priced_equity, debt, revenue_share, other or unknown.

    Default unknown: a wrong label is worse than none. A SAFE is checked first because
    SAFE units are described as 'Series B SAFE Units' and would otherwise look like equity.
    """
    stype = (security_type or "").strip().lower()
    desc = (other_desc or "").strip()
    text = f"{stype} {desc}"
    if not stype and not desc:
        return "unknown"
    if SAFE_TOKEN_RE.search(text) or SAFE_PHRASE_RE.search(text):
        return "safe"
    if CONVERTIBLE_RE.search(text):
        return "convertible_note"
    if REVENUE_RE.search(text):
        return "revenue_share"
    if stype in ("common stock", "preferred stock"):
        return "priced_equity"
    if stype == "debt":
        return "debt"
    if stype == "other" and desc and EQUITY_RE.search(desc):
        return "priced_equity"
    return "other"


def valuation_hint(*texts: str | None) -> str | None:
    """A snippet of free text that mentions a valuation or cap. A hint for a human only."""
    for text in texts:
        if not text:
            continue
        m = VALUATION_RE.search(text)
        if m:
            return " ".join(m.group(0).split())[:240]
    return None


def parse_form_c(xml_text: str, accession: str) -> FormC:
    root = ET.fromstring(xml_text)
    _strip_ns(root)
    info = "formData/issuerInformation/issuerInfo"
    offer = "formData/offeringInformation"
    price, _ = parse_amount(_text(root, f"{offer}/price"))
    sec_type = _text(root, f"{offer}/securityOfferedType")
    other_desc = _text(root, f"{offer}/securityOfferedOtherDesc")
    method = _text(root, f"{offer}/priceDeterminationMethod")
    nature = _first_text(root, "natureOfAmendment")
    progress = _first_text(root, "progressUpdate")
    return FormC(
        accession=accession,
        cik=(_text(root, "headerData/filerInfo/filer/filerCredentials/filerCik") or "").zfill(10),
        submission_type=_text(root, "headerData/submissionType") or "",
        file_number=_text(root, "headerData/filerInfo/filer/fileNumber"),
        issuer_name=_text(root, f"{info}/nameOfIssuer") or "",
        legal_form=_text(root, f"{info}/legalStatus/legalStatusForm"),
        date_incorporation=parse_us_date(_text(root, f"{info}/legalStatus/dateIncorporation")),
        security_type=sec_type,
        security_other_desc=other_desc,
        num_securities=parse_amount(_text(root, f"{offer}/noOfSecurityOffered"))[0],
        price=price,
        offering_amount=parse_amount(_text(root, f"{offer}/offeringAmount"))[0],
        max_offering_amount=parse_amount(_text(root, f"{offer}/maximumOfferingAmount"))[0],
        deadline=parse_us_date(_text(root, f"{offer}/deadlineDate")),
        price_method=method,
        nature_of_amendment=nature,
        progress_update=progress,
        instrument=classify_instrument(sec_type, other_desc),
        valuation_hint=valuation_hint(method, other_desc, nature),
    )


# ---------------------------------------------------------------- discovery


def submissions_listings(client: SecClient, cik: str) -> list[Listing]:
    """Form C family filings in the recent block of data.sec.gov submissions."""
    url = f"https://data.sec.gov/submissions/CIK{cik.zfill(10)}.json"
    recent = json.loads(client.get_text(url)).get("filings", {}).get("recent", {})
    out: list[Listing] = []
    forms = recent.get("form", [])
    numbers = recent.get("fileNumber") or [None] * len(forms)
    for form, acc, filed, number in zip(
        forms, recent.get("accessionNumber", []), recent.get("filingDate", []), numbers,
        strict=False,
    ):  # fmt: skip
        if form in INDEX_FORMS:
            out.append(Listing(form, acc, date.fromisoformat(filed), number or None))
    return out


def group_offerings(cik: str, listings: list[Listing]) -> list[Offering]:
    """One offering per file number. A filing with no file number stands alone."""
    groups: dict[str, list[Listing]] = defaultdict(list)
    for item in listings:
        groups[item.file_number or f"none:{item.accession}"].append(item)
    return [
        Offering(cik, key if not key.startswith("none:") else None, items)
        for key, items in groups.items()
    ]


def index_listings(entries: list[IndexEntry]) -> dict[str, list[Listing]]:
    out: dict[str, list[Listing]] = defaultdict(list)
    for e in entries:
        out[e.cik].append(Listing(e.form_type, e.accession, e.date_filed, None))
    return out


def filing_index_url(cik: str, accession: str) -> str:
    """The EDGAR filing page, which lists the offering documents. A person can open it."""
    return f"{ARCHIVES}/data/{int(cik)}/{accession.replace('-', '')}/{accession}-index.htm"


def fetch_form_c(client: SecClient, cik: str, accession: str) -> FormC:
    return parse_form_c(client.get_text(primary_doc_url(cik, accession)), accession)


# --------------------------------------------------------------- extraction


def _row(
    offering: Offering, latest: FormC, update: FormC | None, in_window: bool
) -> dict[str, str]:
    first = offering.first
    latest_listing = offering.latest
    assert first is not None and latest_listing is not None
    instrument = latest.instrument
    labeled = {"safe": "safe", "priced_equity": "priced"}.get(instrument, "")
    # a SAFE price is a one dollar unit of principal, not a share price
    price = "" if instrument == "safe" or latest.price is None else str(latest.price)
    note = ""
    if update and update.progress_update:
        note = " ".join(update.progress_update.split())[:240]
    return {
        "company_name": latest.issuer_name,
        "cik": offering.cik,
        "file_number": offering.file_number or "",
        "accession": latest_listing.accession,
        "form_type": latest_listing.form,
        "filing_date": latest_listing.filing_date.isoformat(),
        "first_filing_date": first.filing_date.isoformat(),
        "instrument": instrument,
        "labeled_instrument": labeled,
        "amount_target": "" if latest.offering_amount is None else str(latest.offering_amount),
        "amount_max": "" if latest.max_offering_amount is None else str(latest.max_offering_amount),
        "price_per_security": price,
        "cap_or_pre_money": "",
        "valuation_hint": latest.valuation_hint or "",
        "progress_note": note,
        "deadline": latest.deadline.isoformat() if latest.deadline else "",
        "n_filings": str(len(offering.offering_filings)),
        "in_window": "yes" if in_window else "no",
        "source_url": filing_index_url(offering.cik, latest_listing.accession),
        "review_decision": "",
        "review_notes": "",
    }


def extract_candidates(
    client: SecClient,
    since: date,
    until: date,
    include_history: bool = True,
) -> tuple[list[dict[str, str]], ExtractStats]:
    """Find issuers with Form C activity in the window, then build one candidate per offering.

    With include_history, every offering of those issuers found in their submissions listing
    becomes a candidate, because only companies with two or more rounds can be scored.
    """
    stats = ExtractStats()
    entries = entries_between(client, since, until, INDEX_FORMS)
    in_window_listings = index_listings(entries)
    rows: list[dict[str, str]] = []
    for cik in sorted(in_window_listings):
        window_accessions = {i.accession for i in in_window_listings[cik]}
        if not any(i.form in OFFERING_FORMS for i in in_window_listings[cik]):
            continue  # only C-U or C-W in the window, no offering activity to follow
        stats.issuers += 1
        try:
            listings = submissions_listings(client, cik)
        except (SecFetchError, httpx.HTTPError, json.JSONDecodeError) as exc:
            stats.no_submissions += 1
            stats.errors.append(f"submissions {cik}: {exc}")
            listings = in_window_listings[cik]  # amendments cannot be grouped without file numbers
        offerings = group_offerings(cik, listings)
        for offering in offerings:
            touched = any(f.accession in window_accessions for f in offering.filings)
            if not touched and not include_history:
                continue
            if offering.latest is None:
                continue
            stats.offerings += 1
            if offering.withdrawn:
                stats.withdrawn_excluded += 1
                continue
            try:
                latest = fetch_form_c(client, cik, offering.latest.accession)
                upd = offering.latest_update
                update = fetch_form_c(client, cik, upd.accession) if upd else None
            except (SecFetchError, ET.ParseError, httpx.HTTPError) as exc:
                stats.errors.append(f"{offering.latest.accession}: {exc}")
                continue
            rows.append(_row(offering, latest, update, touched))
    rows.sort(key=lambda r: (r["company_name"].lower(), r["first_filing_date"], r["accession"]))
    stats.candidates = len(rows)
    return rows, stats


def read_candidates(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _offering_key(row: dict[str, str]) -> str:
    """One key per offering, so a newer amendment replaces the older row for the same offering."""
    if row.get("file_number"):
        return f"{row['cik']}|{row['file_number']}"
    return f"acc|{row['accession']}"


def write_candidates(path: Path, rows: list[dict[str, str]]) -> int:
    """Write the review file. Reviewer columns survive a rerun, and earlier rows are kept."""
    path.parent.mkdir(parents=True, exist_ok=True)
    merged: dict[str, dict[str, str]] = {}
    if path.exists():
        merged = {_offering_key(r): r for r in read_candidates(path) if r.get("accession")}
    for row in rows:
        key = _offering_key(row)
        old = merged.get(key)
        if old:
            for col in CARRY_OVER:
                row[col] = old.get(col, "") or row[col]
        merged[key] = row
    ordered = sorted(
        merged.values(),
        key=lambda r: (r["company_name"].lower(), r["first_filing_date"], r["accession"]),
    )
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CANDIDATE_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)
    return len(ordered)
