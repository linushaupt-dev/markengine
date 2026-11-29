"""Form D discovery (EDGAR daily index, data.sec.gov submissions) and parsing.

Related persons, street addresses, phone numbers and signer names are never read
into the parsed record, so they cannot reach the database.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation

from markengine.sec_client import SecClient, SecFetchError

ARCHIVES = "https://www.sec.gov/Archives/edgar"
FORM_TYPES = ("D", "D/A")

# industryGroupType values that are not operating companies.
NON_OPERATING_INDUSTRIES = frozenset(
    {
        "pooled investment fund",
        "investing",
        "reits and finance",
        "residential",
        "commercial",
        "construction",
        "other real estate",
        "insurance",
    }
)

SAFE_PATTERNS = (
    re.compile(r"\bSAFEs?\b"),  # upper case token only, so "safe harbor" never matches
    re.compile(r"simple agreements? for future equity", re.I),
)
CONVERTIBLE_PATTERNS = (
    re.compile(r"convertible\s+(promissory\s+)?(note|debt|bridge)", re.I),
    re.compile(r"\bconvertible\b", re.I),
)


@dataclass(frozen=True)
class IndexEntry:
    form_type: str
    company_name: str
    cik: str
    date_filed: date
    accession: str


@dataclass
class FormD:
    accession: str
    cik: str
    entity_name: str
    submission_type: str
    filing_date: date | None
    previous_names: list[str] = field(default_factory=list)
    entity_type: str | None = None
    jurisdiction: str | None = None
    year_of_inc: int | None = None
    state: str | None = None
    is_amendment: bool = False
    previous_accession: str | None = None
    date_first_sale: date | None = None
    first_sale_yet_to_occur: bool = False
    filing_lag_days: int | None = None
    industry_group: str | None = None
    revenue_range: str | None = None
    exemptions: list[str] = field(default_factory=list)
    security_types: list[str] = field(default_factory=list)
    other_security_description: str | None = None
    total_offering_amount: Decimal | None = None
    total_offering_flag: str | None = None
    total_amount_sold: Decimal | None = None
    total_sold_flag: str | None = None
    total_remaining: Decimal | None = None
    total_remaining_flag: str | None = None
    investors_count: int | None = None
    has_non_accredited: bool | None = None
    sales_commissions: Decimal | None = None
    finders_fees: Decimal | None = None
    instrument_hint: str = "unknown"
    is_operating_candidate: bool = True
    non_operating_reason: str | None = None
    source_url: str = ""


# ---------------------------------------------------------------- discovery


def index_url(day: date) -> str:
    quarter = (day.month - 1) // 3 + 1
    return f"{ARCHIVES}/daily-index/{day.year}/QTR{quarter}/form.{day:%Y%m%d}.idx"


def parse_daily_index(
    text: str, form_types: tuple[str, ...] = FORM_TYPES
) -> list[IndexEntry]:
    """Parse form.YYYYMMDD.idx. Columns are fixed width but variable in practice,
    so read the tail tokens (cik, date, file) and the head token (form type)."""
    entries: list[IndexEntry] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[0] not in form_types:
            continue
        path, filed, cik = parts[-1], parts[-2], parts[-3]
        m = re.search(r"/(\d{10}-\d{2}-\d{6})\.txt$", path)
        if not m or not filed.isdigit() or len(filed) != 8:
            continue
        name = " ".join(parts[1:-3])
        entries.append(
            IndexEntry(
                form_type=parts[0],
                company_name=name,
                cik=cik.zfill(10),
                date_filed=date(int(filed[:4]), int(filed[4:6]), int(filed[6:])),
                accession=m.group(1),
            )
        )
    return entries


def primary_doc_url(cik: str, accession: str) -> str:
    return f"{ARCHIVES}/data/{int(cik)}/{accession.replace('-', '')}/primary_doc.xml"


def daily_entries(
    client: SecClient, day: date, form_types: tuple[str, ...] = FORM_TYPES
) -> list[IndexEntry]:
    try:
        return parse_daily_index(client.get_text(index_url(day)), form_types)
    except SecFetchError:
        return []  # weekend, holiday or not yet published


def entries_between(
    client: SecClient, since: date, until: date, form_types: tuple[str, ...] = FORM_TYPES
) -> list[IndexEntry]:
    out: list[IndexEntry] = []
    day = since
    while day <= until:
        if day.weekday() < 5:
            out.extend(daily_entries(client, day, form_types))
        day += timedelta(days=1)
    return out


def submissions_form_d(client: SecClient, cik: str) -> list[IndexEntry]:
    """Form D and D/A filings listed in the recent block of data.sec.gov submissions."""
    url = f"https://data.sec.gov/submissions/CIK{cik.zfill(10)}.json"
    data = json.loads(client.get_text(url))
    recent = data.get("filings", {}).get("recent", {})
    name = data.get("name", "")
    out: list[IndexEntry] = []
    for form, acc, filed in zip(
        recent.get("form", []),
        recent.get("accessionNumber", []),
        recent.get("filingDate", []),
        strict=False,
    ):
        if form in FORM_TYPES:
            out.append(IndexEntry(form, name, cik.zfill(10), date.fromisoformat(filed), acc))
    return out


# ------------------------------------------------------------------ parsing


def parse_amount(raw: str | None) -> tuple[Decimal | None, str | None]:
    """Return (amount, flag). Never coerces: Indefinite or junk gives (None, flag)."""
    if raw is None or not raw.strip():
        return None, None
    text = raw.strip()
    if text.lower() == "indefinite":
        return None, "indefinite"
    try:
        value = Decimal(text.replace(",", "").replace("$", ""))
    except InvalidOperation:
        return None, "unparseable"
    if not value.is_finite() or value < 0:
        return None, "unparseable"
    return value, None


def detect_instrument(text: str | None) -> str:
    """safe, convertible or unknown. Default unknown: a wrong label is worse than none."""
    if not text:
        return "unknown"
    if any(p.search(text) for p in SAFE_PATTERNS):
        return "safe"
    if any(p.search(text) for p in CONVERTIBLE_PATTERNS):
        return "convertible"
    return "unknown"


def classify_operating(industry: str | None, pooled_flag: bool) -> tuple[bool, str | None]:
    if pooled_flag:
        return False, "pooled_investment_fund_flag"
    if industry and industry.strip().lower() in NON_OPERATING_INDUSTRIES:
        return False, f"industry:{industry.strip()}"
    return True, None


def _text(root: ET.Element, path: str) -> str | None:
    node = root.find(path)
    if node is None or node.text is None:
        return None
    value = node.text.strip()
    return value or None


def _bool(root: ET.Element, path: str) -> bool | None:
    value = _text(root, path)
    return None if value is None else value.lower() == "true"


def _int(value: str | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def _date(value: str | None) -> date | None:
    try:
        return date.fromisoformat(value) if value else None
    except ValueError:
        return None


SECURITY_FLAGS = (
    ("isEquityType", "equity"),
    ("isDebtType", "debt"),
    ("isOptionToAcquireType", "option"),
    ("isSecurityToBeAcquiredType", "security_to_be_acquired"),
    ("isPooledInvestmentFundType", "pooled_investment_fund"),
    ("isMineralPropertyType", "mineral_property"),
    ("isTenantInCommonType", "tenant_in_common"),
    ("isOtherType", "other"),
)


def parse_form_d(xml_text: str, accession: str, filing_date: date | None) -> FormD:
    root = ET.fromstring(xml_text)
    issuer = "primaryIssuer"
    offering = "offeringData"

    prev_names = [
        (n.text or "").strip()
        for n in root.findall(f"{issuer}/issuerPreviousNameList/value")
        if (n.text or "").strip() and (n.text or "").strip().lower() != "none"
    ]
    securities = [
        label
        for tag, label in SECURITY_FLAGS
        if _bool(root, f"{offering}/typesOfSecuritiesOffered/{tag}")
    ]
    other_desc = _text(root, f"{offering}/typesOfSecuritiesOffered/descriptionOfOtherType")
    pooled = "pooled_investment_fund" in securities
    industry = _text(root, f"{offering}/industryGroup/industryGroupType")
    operating, reason = classify_operating(industry, pooled)

    total, total_flag = parse_amount(
        _text(root, f"{offering}/offeringSalesAmounts/totalOfferingAmount")
    )
    sold, sold_flag = parse_amount(_text(root, f"{offering}/offeringSalesAmounts/totalAmountSold"))
    remaining, rem_flag = parse_amount(
        _text(root, f"{offering}/offeringSalesAmounts/totalRemaining")
    )
    commissions, _ = parse_amount(
        _text(root, f"{offering}/salesCommissionsFindersFees/salesCommissions/dollarAmount")
    )
    finders, _ = parse_amount(
        _text(root, f"{offering}/salesCommissionsFindersFees/findersFees/dollarAmount")
    )

    first_sale = _date(_text(root, f"{offering}/typeOfFiling/dateOfFirstSale/value"))
    yet = bool(_bool(root, f"{offering}/typeOfFiling/dateOfFirstSale/yetToOccur"))
    lag = (filing_date - first_sale).days if filing_date and first_sale else None
    cik = (_text(root, f"{issuer}/cik") or "").zfill(10)

    return FormD(
        accession=accession,
        cik=cik,
        entity_name=_text(root, f"{issuer}/entityName") or "",
        submission_type=_text(root, "submissionType") or "D",
        filing_date=filing_date,
        previous_names=prev_names,
        entity_type=_text(root, f"{issuer}/entityType"),
        jurisdiction=_text(root, f"{issuer}/jurisdictionOfInc"),
        year_of_inc=_int(_text(root, f"{issuer}/yearOfInc/value")),
        state=_text(root, f"{issuer}/issuerAddress/stateOrCountry"),
        is_amendment=bool(_bool(root, f"{offering}/typeOfFiling/newOrAmendment/isAmendment")),
        previous_accession=_text(
            root, f"{offering}/typeOfFiling/newOrAmendment/previousAccessionNumber"
        ),
        date_first_sale=first_sale,
        first_sale_yet_to_occur=yet,
        filing_lag_days=lag,
        industry_group=industry,
        revenue_range=_text(root, f"{offering}/issuerSize/revenueRange"),
        exemptions=[
            (n.text or "").strip()
            for n in root.findall(f"{offering}/federalExemptionsExclusions/item")
            if (n.text or "").strip()
        ],
        security_types=securities,
        other_security_description=other_desc,
        total_offering_amount=total,
        total_offering_flag=total_flag,
        total_amount_sold=sold,
        total_sold_flag=sold_flag,
        total_remaining=remaining,
        total_remaining_flag=rem_flag,
        investors_count=_int(_text(root, f"{offering}/investors/totalNumberAlreadyInvested")),
        has_non_accredited=_bool(root, f"{offering}/investors/hasNonAccreditedInvestors"),
        sales_commissions=commissions,
        finders_fees=finders,
        instrument_hint=detect_instrument(other_desc),
        is_operating_candidate=operating,
        non_operating_reason=reason,
        source_url=primary_doc_url(cik, accession) if cik else "",
    )


def fetch_form_d(client: SecClient, entry: IndexEntry) -> FormD:
    xml_text = client.get_text(primary_doc_url(entry.cik, entry.accession))
    return parse_form_d(xml_text, entry.accession, entry.date_filed)
