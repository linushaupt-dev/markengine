"""Form C parsing, instrument classification, amendment handling and the review file.

Fixtures are real filings with people and addresses stripped. Index lines are built from the
real accession numbers and dates of those filings. Withdrawal cases are constructed inline and
are not data.
"""

import csv
import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from markengine import formc
from markengine.sec_client import SecClient
from tests.conftest import FIXTURES

FC = FIXTURES / "formc"
INDEX = {
    "20261104": [
        ("C/A", "Satschel, Inc", "2130880", "0002130880-26-000010"),
        ("C/A", "Satschel, Inc", "2130880", "0002130880-26-000012"),
        ("C", "Solar Development Group, LLC", "2137687", "0002137687-26-000010"),
    ],
    "20261105": [
        ("C/A", "Satschel, Inc", "2130880", "0002130880-26-000014"),
        ("C/A", "Innovega Inc.", "1474232", "0001474232-26-000016"),
        ("C/A", "Standard Carbon Technology Inc.", "2067619", "0002067619-26-000001"),
        ("C", "Agent Lift, Inc.", "2162792", "0002162792-26-000002"),
        ("C/A", "Hollywood Hills, LLC", "2157941", "0002157941-26-000004"),
        ("C-U", "Automated Retail Technologies LLC", "1905238", "0001872856-26-000363"),
    ],
}


def _index_text(day: str) -> str:
    lines = [
        f"{form:<6}{name:<50}{cik:>10}  {day}  edgar/data/{cik}/{acc}.txt"
        for form, name, cik, acc in INDEX[day]
    ]
    return "Form Type   Company Name   CIK   Date Filed  File Name\n" + "-" * 60 + "\n" + "\n".join(
        lines
    )


def make_transport(extra_submissions: dict[str, str] | None = None) -> httpx.MockTransport:
    submissions = {"0002130880": (FC / "submissions_CIK0002130880.json").read_text()}
    submissions.update(extra_submissions or {})

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        for day in INDEX:
            if url.endswith(f"form.{day}.idx"):
                return httpx.Response(200, text=_index_text(day))
        if "/submissions/CIK" in url:
            cik = url.rsplit("CIK", 1)[1].split(".")[0]
            return httpx.Response(200, text=submissions[cik]) if cik in submissions else (
                httpx.Response(404)
            )
        if url.endswith("primary_doc.xml"):
            nodash = url.split("/")[-2]
            acc = f"{nodash[:10]}-{nodash[10:12]}-{nodash[12:]}"
            path = FC / f"{acc}.xml"
            if path.exists():
                return httpx.Response(200, text=path.read_text(encoding="utf-8"))
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def edited_submissions(
    withdraw_on: str | None = None, split_accession: str | None = None
) -> str:
    """Satschel listing, optionally with a later C-W row or one filing split off."""
    data = json.loads((FC / "submissions_CIK0002130880.json").read_text())
    recent = data["filings"]["recent"]
    if withdraw_on:
        for key, value in (
            ("form", "C-W"),
            ("accessionNumber", "0002130880-26-000099"),
            ("filingDate", withdraw_on),
            ("fileNumber", "020-37379"),
        ):
            recent[key].append(value)
    if split_accession:
        recent["fileNumber"][recent["accessionNumber"].index(split_accession)] = "020-99999"
    return json.dumps(data)


def make_client(tmp_path: Path, transport: httpx.MockTransport | None = None) -> SecClient:
    return SecClient(
        tmp_path / "cache",
        user_agent="Test test@example.com",
        transport=transport or make_transport(),
        sleep=lambda s: None,
    )


def parse(acc: str) -> formc.FormC:
    return formc.parse_form_c((FC / f"{acc}.xml").read_text(encoding="utf-8"), acc)


# ----------------------------------------------------------------- parsing


def test_priced_common_stock_has_price_but_no_valuation() -> None:
    f = parse("0001474232-26-000016")
    assert f.issuer_name == "Innovega Inc."
    assert f.cik == "0001474232"
    assert f.submission_type == "C/A"
    assert f.file_number == "020-37336"
    assert f.instrument == "priced_equity"
    assert f.price == Decimal("5.50000")
    assert f.max_offering_amount == Decimal("2753949.00")
    assert f.deadline == date(2027, 2, 1)
    assert f.nature_of_amendment and "Campaign End Date" in f.nature_of_amendment
    assert f.valuation_hint is None


def test_safe_is_classified_and_carries_no_share_price_meaning() -> None:
    f = parse("0002162792-26-000002")
    assert f.instrument == "safe"
    assert f.price == Decimal("1.00000")  # a one dollar unit, not a share price
    assert f.file_number is None  # a new Form C has no file number in the XML


def test_safe_units_with_series_name_are_not_mistaken_for_equity() -> None:
    f = parse("0002130880-26-000014")
    assert f.instrument == "safe"
    assert f.valuation_hint and "$100M" in f.valuation_hint


def test_debt_and_revenue_share_are_not_priced_or_safe() -> None:
    assert parse("0002137687-26-000010").instrument == "debt"
    assert parse("0002157941-26-000004").instrument == "revenue_share"


def test_progress_update_text_is_read() -> None:
    f = parse("0001872856-26-000363")
    assert f.submission_type == "C-U"
    assert f.progress_update and "final raise amount" in f.progress_update


@pytest.mark.parametrize(
    ("stype", "desc", "expected"),
    [
        ("Common Stock", None, "priced_equity"),
        ("Preferred Stock", None, "priced_equity"),
        ("Other", "Class B Common Stock", "priced_equity"),
        ("Other", "Common Units", "priced_equity"),
        ("Other", "Simple Agreement for Future Equity (SAFE)", "safe"),
        ("Other", "Convertible Promissory Note", "convertible_note"),
        ("Debt", None, "debt"),
        ("Debt", "convertible notes", "convertible_note"),
        ("Other", "Revenue Participation Interest", "revenue_share"),
        ("Other", "something unusual", "other"),
        (None, None, "unknown"),
    ],
)
def test_classify_instrument(stype: str | None, desc: str | None, expected: str) -> None:
    assert formc.classify_instrument(stype, desc) == expected


def test_safe_harbor_text_is_not_a_safe() -> None:
    assert formc.classify_instrument("Other", "Forward looking safe harbor units") != "safe"


# ------------------------------------------------------------ amendment logic


def _l(form: str, acc: str, day: int, number: str | None = "020-1") -> formc.Listing:
    return formc.Listing(form, acc, date(2026, 10, day), number)


def test_latest_amendment_wins_and_first_filing_is_the_original() -> None:
    offering = formc.group_offerings(
        "1", [_l("C", "a-1", 1), _l("C/A", "a-3", 5), _l("C/A", "a-2", 3)]
    )[0]
    assert offering.latest and offering.latest.accession == "a-3"
    assert offering.first and offering.first.accession == "a-1"


def test_filings_with_different_file_numbers_are_separate_offerings() -> None:
    offerings = formc.group_offerings(
        "1", [_l("C", "a-1", 1, "020-1"), _l("C", "a-2", 2, "020-2")]
    )
    assert len(offerings) == 2


def test_withdrawal_after_the_offering_excludes_it() -> None:
    offering = formc.group_offerings("1", [_l("C", "a-1", 1), _l("C-W", "a-2", 4)])[0]
    assert offering.withdrawn


def test_update_is_not_a_withdrawal_and_is_found() -> None:
    offering = formc.group_offerings("1", [_l("C", "a-1", 1), _l("C-U", "a-2", 4)])[0]
    assert not offering.withdrawn
    assert offering.latest_update and offering.latest_update.accession == "a-2"


# ----------------------------------------------------------------- extraction


def run_extract(tmp_path: Path, **kw: bool):
    client = make_client(tmp_path)
    return formc.extract_candidates(client, date(2026, 11, 4), date(2026, 11, 5), **kw)


def test_extract_follows_amendments_so_latest_wins(tmp_path: Path) -> None:
    rows, stats = run_extract(tmp_path)
    satschel = [r for r in rows if r["company_name"].startswith("Satschel")]
    assert len(satschel) == 1  # one C and three C/A are one offering
    row = satschel[0]
    assert row["accession"] == "0002130880-26-000014"
    assert row["n_filings"] == "4"
    assert row["first_filing_date"] == "2026-09-09"
    assert row["instrument"] == "safe"
    assert row["labeled_instrument"] == "safe"
    assert row["price_per_security"] == ""  # a SAFE unit price is not a share price
    assert "$100M" in row["valuation_hint"]
    assert row["cap_or_pre_money"] == ""  # never filled automatically
    assert row["source_url"].endswith("0002130880-26-000014-index.htm")
    assert stats.withdrawn_excluded == 0


def test_extract_leaves_valuation_blank_and_marks_priced_rows(tmp_path: Path) -> None:
    rows, _ = run_extract(tmp_path)
    by_name = {r["company_name"]: r for r in rows}
    innovega = by_name["Innovega Inc."]
    assert innovega["labeled_instrument"] == "priced"
    assert innovega["price_per_security"] == "5.50000"
    assert all(r["cap_or_pre_money"] == "" for r in rows)
    assert by_name["Solar Development Group, LLC"]["labeled_instrument"] == ""  # debt
    assert by_name["Hollywood Hills, LLC"]["labeled_instrument"] == ""  # revenue share


def test_issuer_with_only_a_progress_update_is_not_a_candidate(tmp_path: Path) -> None:
    rows, stats = run_extract(tmp_path)
    assert "Automated Retail Technologies LLC" not in {r["company_name"] for r in rows}
    assert stats.issuers == 6  # the C-U only issuer is not counted


def test_missing_submissions_falls_back_and_is_counted(tmp_path: Path) -> None:
    rows, stats = run_extract(tmp_path)
    assert stats.no_submissions == 5  # every issuer except Satschel has no submissions served
    assert any(r["company_name"] == "Agent Lift, Inc." for r in rows)


def test_withdrawn_offering_is_excluded(tmp_path: Path) -> None:
    sub = edited_submissions(withdraw_on="2026-11-06")  # filed after the amendments
    client = make_client(tmp_path, make_transport({"0002130880": sub}))
    rows, stats = formc.extract_candidates(client, date(2026, 11, 4), date(2026, 11, 5))
    assert stats.withdrawn_excluded == 1
    assert not [r for r in rows if r["company_name"].startswith("Satschel")]


def test_review_file_keeps_reviewer_columns_and_replaces_the_same_offering(
    tmp_path: Path,
) -> None:
    out = tmp_path / "review" / "formc_candidates.csv"
    rows, _ = run_extract(tmp_path)
    assert formc.write_candidates(out, rows) == len(rows)
    edited = formc.read_candidates(out)
    for r in edited:
        if r["company_name"].startswith("Satschel"):
            r["review_decision"] = "price from offering memo"
            r["accession"] = "0002130880-26-000012"  # pretend an older amendment was stored
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=formc.CANDIDATE_COLUMNS)
        w.writeheader()
        w.writerows(edited)

    rows2, _ = run_extract(tmp_path / "second")
    total = formc.write_candidates(out, rows2)
    again = formc.read_candidates(out)
    assert total == len(rows2)  # no duplicate offering rows
    satschel = [r for r in again if r["company_name"].startswith("Satschel")]
    assert len(satschel) == 1
    assert satschel[0]["accession"] == "0002130880-26-000014"  # newest amendment replaced it
    assert satschel[0]["review_decision"] == "price from offering memo"


def test_window_only_skips_untouched_offerings(tmp_path: Path) -> None:
    sub = edited_submissions(split_accession="0002130880-26-000010")  # filed 2026-11-04
    client = make_client(tmp_path, make_transport({"0002130880": sub}))
    day = date(2026, 11, 5)  # the window holds only the newest amendment
    full, _ = formc.extract_candidates(client, day, day)
    windowed, _ = formc.extract_candidates(client, day, day, include_history=False)
    sat_full = [r for r in full if r["company_name"].startswith("Satschel")]
    sat_win = [r for r in windowed if r["company_name"].startswith("Satschel")]
    assert sorted(r["in_window"] for r in sat_full) == ["no", "yes"]
    assert [r["in_window"] for r in sat_win] == ["yes"]
