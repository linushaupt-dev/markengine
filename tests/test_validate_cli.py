"""markengine labeled validate FILE. Rows are constructed for the test and are not data."""

from datetime import date, timedelta
from pathlib import Path

import pytest

from markengine import cli, entities, labeled, storage

HEADER = ",".join(labeled.COLUMNS)


def row(**kw: str) -> str:
    base = {
        "company_id": "1", "round_date": "2024-03-01", "instrument": "safe", "amount": "500000",
        "cap_or_pre_money": "8000000", "source_url": "https://example.com/filing",
        "notes": "", "stage": "seed", "sector": "software",
    }  # fmt: skip
    base.update(kw)
    return ",".join(base[c] for c in labeled.COLUMNS)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "test.db"
    conn = storage.connect(path)
    entities.get_or_create_company(conn, "0000000001", "Alpha Labs Inc")
    conn.commit()
    conn.close()
    return path


def run(db: Path, tmp_path: Path, lines: list[str], capsys) -> tuple[int, str]:
    csv_path = tmp_path / "rows.csv"
    csv_path.write_text("\n".join([HEADER, *lines]) + "\n")
    code = cli.main(["--db", str(db), "labeled", "validate", str(csv_path)])
    return code, capsys.readouterr().out


def test_good_file_passes(db: Path, tmp_path: Path, capsys) -> None:
    code, out = run(db, tmp_path, [row()], capsys)
    assert code == 0
    assert "rows valid: 1" in out and "rows rejected: 0" in out


def test_each_rule_gives_its_own_line_error(db: Path, tmp_path: Path, capsys) -> None:
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    lines = [
        row(round_date="2024-01-01"),  # line 2, fine
        row(source_url="", round_date="2024-02-01"),  # line 3
        row(round_date="", instrument="priced"),  # line 4
        row(instrument="", round_date="2024-04-01"),  # line 5
        row(cap_or_pre_money="", round_date="2024-05-01"),  # line 6
        row(round_date=tomorrow, instrument="priced"),  # line 7
        row(amount="0", round_date="2024-06-01"),  # line 8
        row(amount="-100", round_date="2024-07-01"),  # line 9
        row(round_date="2024-01-01"),  # line 10, duplicate of line 2
    ]
    code, out = run(db, tmp_path, lines, capsys)
    assert code == 1
    assert "line 3: missing source_url" in out
    assert "line 4: missing round_date" in out
    assert "line 5: missing instrument" in out
    assert "line 6: missing cap_or_pre_money" in out
    assert "line 7: round_date is in the future" in out
    assert "line 8: amount must be positive" in out
    assert "line 9: amount must be positive" in out
    assert "line 10: duplicate of line 2" in out
    assert "line 2:" not in out
    assert "rows valid: 1" in out and "rows rejected: 8" in out


def test_all_problems_in_one_row_are_reported_together(
    db: Path, tmp_path: Path, capsys
) -> None:
    code, out = run(db, tmp_path, [row(source_url="", cap_or_pre_money="", amount="0")], capsys)
    assert code == 1
    line = next(ln for ln in out.splitlines() if ln.strip().startswith("line 2:"))
    assert "missing source_url" in line
    assert "missing cap_or_pre_money" in line
    assert "amount must be positive" in line


def test_validate_does_not_load_anything(db: Path, tmp_path: Path, capsys) -> None:
    run(db, tmp_path, [row()], capsys)
    conn = storage.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM labeled_rounds").fetchone()[0] == 0


def test_unknown_company_and_missing_file(db: Path, tmp_path: Path, capsys) -> None:
    code, out = run(db, tmp_path, [row(company_id="42")], capsys)
    assert code == 1 and "unknown company_id 42" in out
    assert cli.main(["--db", str(db), "labeled", "validate", str(tmp_path / "nope.csv")]) == 2
