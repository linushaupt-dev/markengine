from datetime import date
from decimal import Decimal

import pytest

from markengine import formd
from tests.conftest import FIXTURES, read_fixture


def parse(acc: str, filed: date | None = date(2026, 11, 6)) -> formd.FormD:
    return formd.parse_form_d(read_fixture(acc), acc, filed)


def test_parse_daily_index_fixture() -> None:
    entries = formd.parse_daily_index((FIXTURES / "form.20261106.idx").read_text())
    assert len(entries) == 7
    amend = next(e for e in entries if e.form_type == "D/A")
    assert amend.accession == "0001930994-26-000001"
    assert amend.cik == "0001930994"
    assert amend.company_name == "CARI Health, Inc."
    assert amend.date_filed == date(2026, 11, 6)


def test_index_ignores_other_forms() -> None:
    text = (
        "10-K    Foo Inc   123   20261106   edgar/data/123/0000000123-26-000001.txt\n"
        "D       Bar Inc   456   20261106   edgar/data/456/0000000456-26-000001.txt\n"
    )
    assert [e.company_name for e in formd.parse_daily_index(text)] == ["Bar Inc"]


def test_index_url_quarter() -> None:
    assert formd.index_url(date(2026, 11, 6)).endswith("/2026/QTR4/form.20261106.idx")


def test_safe_operating_filing() -> None:
    f = parse("0002162328-26-000001")
    assert f.cik == "0002162328"
    assert f.entity_name == "Aureum Studios Inc."
    assert f.instrument_hint == "safe"
    assert f.is_operating_candidate is True
    assert f.total_amount_sold == Decimal("250000")
    assert f.investors_count == 2
    assert f.date_first_sale == date(2026, 9, 6)
    assert f.filing_lag_days == 61
    assert "06b" in f.exemptions
    assert f.is_amendment is False


def test_pooled_fund_flagged_but_kept() -> None:
    f = parse("0002153002-26-000001")
    assert f.is_operating_candidate is False
    assert f.non_operating_reason == "pooled_investment_fund_flag"
    assert f.industry_group == "Residential"
    assert f.total_amount_sold == Decimal("800000")


def test_amendment_links_previous_accession() -> None:
    f = parse("0001930994-26-000001")
    assert f.submission_type == "D/A"
    assert f.is_amendment is True
    assert f.previous_accession == "0001930994-25-000002"
    assert f.instrument_hint == "convertible"
    assert f.total_amount_sold == Decimal("280000")


def test_indefinite_is_null_with_flag() -> None:
    f = parse("0002160776-26-000001")
    assert f.total_offering_amount is None
    assert f.total_offering_flag == "indefinite"


def test_yet_to_occur_first_sale() -> None:
    f = parse("0002162992-26-000001")
    assert f.date_first_sale is None
    assert f.filing_lag_days is None


def test_no_individuals_on_parsed_record() -> None:
    f = parse("0002162328-26-000001")
    blob = repr(f).lower()
    assert "street" not in blob and "related" not in blob


@pytest.mark.parametrize(
    ("raw", "value", "flag"),
    [
        ("800000", Decimal("800000"), None),
        ("1,250,000", Decimal("1250000"), None),
        ("Indefinite", None, "indefinite"),
        ("indefinite", None, "indefinite"),
        ("about a million", None, "unparseable"),
        ("-5", None, "unparseable"),
        ("NaN", None, "unparseable"),
        ("", None, None),
        (None, None, None),
    ],
)
def test_parse_amount_never_coerces(
    raw: str | None, value: Decimal | None, flag: str | None
) -> None:
    assert formd.parse_amount(raw) == (value, flag)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Simple Agreement for Future Equity (SAFE)", "safe"),
        ("SAFEs convertible into equity", "safe"),
        ("simple agreements for future equity", "safe"),
        ("Convertible Promissory Notes", "convertible"),
        ("Class B units", "unknown"),
        ("safe harbor units", "unknown"),
        ("Warrants", "unknown"),
        ("", "unknown"),
        (None, "unknown"),
    ],
)
def test_detect_instrument_defaults_to_unknown(text: str | None, expected: str) -> None:
    assert formd.detect_instrument(text) == expected
