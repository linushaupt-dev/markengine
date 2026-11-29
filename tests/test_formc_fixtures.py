"""Fixture hygiene: the saved Form C filings must not carry individuals or street addresses."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

FORMC = Path(__file__).parent / "fixtures" / "formc"
PEOPLE_TAGS = {
    "street1", "street2", "city", "zipCode", "issuerSignature", "personSignature",
    "issuerTitle", "personTitle", "compensationAmount", "financialInterest",
}  # fmt: skip
FILES = sorted(FORMC.glob("*-*-*.xml"))


def test_fixtures_exist() -> None:
    assert len(FILES) >= 5


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_people_and_addresses_are_blank(path: Path) -> None:
    for el in ET.parse(path).getroot().iter():
        if el.tag.split("}")[-1] in PEOPLE_TAGS:
            assert not (el.text or "").strip(), f"{path.name}: {el.tag} not stripped"


def test_submissions_fixture_groups_one_offering() -> None:
    data = json.loads((FORMC / "submissions_CIK0002130880.json").read_text())
    recent = data["filings"]["recent"]
    assert set(recent["fileNumber"]) == {"020-37379"}
    assert recent["form"].count("C/A") == 3
    assert recent["form"].count("C") == 1
