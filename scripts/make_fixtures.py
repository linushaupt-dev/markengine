"""Build test fixtures from real cached Form D filings with people and addresses stripped.

Removed: related persons, street and city and zip, phone numbers, signer names, every free
text clarification field, and the total of proceeds used for payments to officers, directors
and promoters. Kept: structure and all fields the parser reads.
Run: uv run python scripts/make_fixtures.py
"""

import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

from markengine.formd import (
    index_url,
    parse_daily_index,
    primary_doc_url,
)
from markengine.sec_client import SecClient

OUT = Path("tests/fixtures")
DAY = date(2026, 11, 6)
ACCESSIONS = [
    "0002162328-26-000001",  # SAFE, operating
    "0002153002-26-000001",  # pooled fund (residential real estate)
    "0001930994-26-000001",  # amendment, convertible notes, biotech
    "0001930994-25-000002",  # its original filing
    "0002160776-26-000001",  # Indefinite offering amount
    "0002163963-26-000001",  # two separate new D filings, same issuer
    "0002163963-26-000002",
    "0002162992-26-000001",  # first sale yet to occur, zero sold
]
DROP_TAGS = {"relatedPersonsList", "issuerPhoneNumber"}
BLANK_TAGS = {
    "street1", "street2", "city", "zipCode", "signatureName", "nameOfSigner",
    "signatureTitle", "clarificationOfResponse", "issuerName",
}  # fmt: skip


def strip(xml_text: str) -> str:
    root = ET.fromstring(xml_text)
    for parent in root.iter():
        for child in list(parent):
            if child.tag in DROP_TAGS:
                parent.remove(child)
    for el in root.iter():
        if el.tag in BLANK_TAGS:
            el.text = ""
    # payments to officers, directors and promoters
    for el in root.findall(".//grossProceedsUsed/dollarAmount"):
        el.text = None
    return ET.tostring(root, encoding="unicode")


def main() -> None:
    client = SecClient(Path(".cache/sec"))
    entries = parse_daily_index(client.get_text(index_url(DAY)))
    by_acc = {e.accession: e for e in entries}
    OUT.mkdir(parents=True, exist_ok=True)
    kept_lines = []
    for acc in ACCESSIONS:
        entry = by_acc.get(acc)
        # a predecessor outside the index day has the same cik as its amendment
        cik = entry.cik if entry else ACC_CIK[acc]
        xml_text = client.get_text(primary_doc_url(cik, acc))
        (OUT / f"{acc}.xml").write_text(strip(xml_text), encoding="utf-8")
        if entry:
            kept_lines.append(
                f"{entry.form_type:<6}{entry.company_name:<50}{int(entry.cik):>10}"
                f"  {entry.date_filed:%Y%m%d}  edgar/data/{int(entry.cik)}/{acc}.txt"
            )
    header = "Form Type   Company Name   CIK   Date Filed  File Name\n" + "-" * 60
    (OUT / f"form.{DAY:%Y%m%d}.idx").write_text(header + "\n" + "\n".join(kept_lines) + "\n")


ACC_CIK = {"0001930994-25-000002": "0001930994"}

if __name__ == "__main__":
    main()
