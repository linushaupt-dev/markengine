"""Build Form C test fixtures from real EDGAR filings with people and addresses stripped.

Removed: street, city and zip of issuers and co issuers, every signer name and title, and the
free text compensation and financial interest fields, and the end of one amendment note that
referred to a company officer. Kept: the structure and every field the parser reads,
including issuer names, which are public company names.
Run: uv run python scripts/make_formc_fixtures.py
Fetches go through SecClient, so they are rate limited and cached on disk.
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

from markengine.sec_client import SecClient

OUT = Path("tests/fixtures/formc")
FORMC_NS = "http://www.sec.gov/edgar/formc"
COMMON_NS = "http://www.sec.gov/edgar/common"

# (cik, accession, note)
FILINGS = [
    ("1474232", "0001474232-26-000016", "priced common stock, amendment"),
    ("2067619", "0002067619-26-000001", "priced common stock, amendment"),
    ("2162792", "0002162792-26-000002", "SAFE, new filing, co issuer vehicle"),
    ("2130880", "0002130880-26-000010", "SAFE, amendment 1 of 3 for one offering"),
    ("2130880", "0002130880-26-000014", "SAFE, amendment 3 of 3, valuation range in text"),
    ("2137687", "0002137687-26-000010", "debt"),
    ("2157941", "0002157941-26-000004", "revenue participation, amendment"),
    ("1905238", "0001872856-26-000363", "C-U progress update with the final raise amount"),
]
SUBMISSIONS_CIK = "0002130880"
# amendment notes cut after this phrase, because the rest referred to a company officer
CUT_NOTE_AFTER = {"0002157941-26-000004": "updates the Investment Perks"}

BLANK_TAGS = {
    "street1", "street2", "city", "zipCode", "issuerSignature", "personSignature",
    "issuerTitle", "personTitle", "compensationAmount", "financialInterest",
}  # fmt: skip


def strip(xml_text: str, cut_after: str | None = None) -> str:
    ET.register_namespace("", FORMC_NS)
    ET.register_namespace("com", COMMON_NS)
    root = ET.fromstring(xml_text)
    for el in root.iter():
        if el.tag.split("}")[-1] in BLANK_TAGS:
            el.text = ""
        if cut_after and el.tag.split("}")[-1] == "natureOfAmendment" and el.text:
            head, found, _ = el.text.partition(cut_after)
            if not found:
                raise ValueError("amendment note changed, check it by hand")
            el.text = head + found
    return ET.tostring(root, encoding="unicode")


def trimmed_submissions(raw: str) -> str:
    """Keep the real filings.recent layout (parallel arrays) with Form C family rows only."""
    recent = json.loads(raw)["filings"]["recent"]
    keys = ("form", "accessionNumber", "filingDate", "fileNumber")
    keep = [i for i in range(len(recent["form"])) if recent["form"][i].startswith("C")]
    trimmed = {k: [recent[k][i] for i in keep] for k in keys}
    return json.dumps({"cik": SUBMISSIONS_CIK, "filings": {"recent": trimmed}}, indent=1)


def main() -> None:
    client = SecClient(Path(".cache/sec"))
    OUT.mkdir(parents=True, exist_ok=True)
    for cik, acc, _note in FILINGS:
        nodash = acc.replace("-", "")
        url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{nodash}/primary_doc.xml"
        (OUT / f"{acc}.xml").write_text(
            strip(client.get_text(url), CUT_NOTE_AFTER.get(acc)), encoding="utf-8"
        )
    raw = client.get_text(f"https://data.sec.gov/submissions/CIK{SUBMISSIONS_CIK}.json")
    (OUT / f"submissions_CIK{SUBMISSIONS_CIK}.json").write_text(trimmed_submissions(raw))


if __name__ == "__main__":
    main()
