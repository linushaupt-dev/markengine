import dataclasses
import math
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from markengine import backtest, cli, labeled, storage
from markengine.backtest import BaselineLastRound, LabeledRound, Target
from markengine.config import load_config
from tests.conftest import FIXTURES

SYNTHETIC = FIXTURES / "SYNTHETIC_labeled_rounds.csv"
TODAY = date(2026, 11, 8)


def db_with_companies(n: int = 7):
    conn = storage.connect(":memory:")
    for i in range(1, n + 1):
        conn.execute(
            "INSERT INTO companies (id, cik, name, normalized_name) VALUES (?,?,?,?)",
            (i, str(i).zfill(10), f"Synthetic {i}", f"synthetic {i}"),
        )
    conn.commit()
    return conn


def loaded_rounds() -> list[LabeledRound]:
    conn = db_with_companies()
    labeled.load_labeled_csv(conn, SYNTHETIC, load_config(), allow_synthetic=True, today=TODAY)
    return backtest.load_rounds(conn)


# ---------------------------------------------------------------- loader


def test_template_has_exact_columns(tmp_path: Path) -> None:
    out = tmp_path / "t.csv"
    labeled.write_template(out)
    assert out.read_text().strip().split(",")[:7] == [
        "company_id", "round_date", "instrument", "amount",
        "cap_or_pre_money", "source_url", "notes",
    ]  # fmt: skip


def test_synthetic_rows_are_refused_by_default() -> None:
    conn = db_with_companies()
    report = labeled.load_labeled_csv(conn, SYNTHETIC, load_config(), today=TODAY)
    assert report.loaded == 0
    assert len(report.rejected) == 15
    assert "synthetic rows are not allowed" in report.rejected[0][1]


def test_cli_cannot_load_synthetic_fixture(tmp_path: Path) -> None:
    db = tmp_path / "x.db"
    conn = storage.connect(db)
    conn.execute("INSERT INTO companies (id, cik, name, normalized_name) VALUES (1,'1','a','a')")
    conn.commit()
    conn.close()
    assert cli.main(["--db", str(db), "labeled", "load", str(SYNTHETIC)]) == 1
    assert cli.main(["--db", str(db), "backtest", "--model", "baseline"]) == 0
    conn = storage.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM labeled_rounds").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM backtests").fetchone()[0] == 0


def test_loader_report_counts_per_stage() -> None:
    conn = db_with_companies()
    report = labeled.load_labeled_csv(
        conn, SYNTHETIC, load_config(), allow_synthetic=True, today=TODAY
    )
    assert report.rows_read == 15 and report.loaded == 15 and not report.rejected
    assert report.by_stage == {
        "seed": 7, "series_a": 3, "series_b": 1, "pre_seed": 2, "unlabeled": 2,
    }  # fmt: skip
    assert report.by_instrument == {"priced": 11, "safe": 4}
    assert report.companies_with_two_plus == 6
    assert "rows per stage" in report.render()


GOOD = {
    "company_id": "1", "round_date": "2024-01-01", "instrument": "priced", "amount": "1000000",
    "cap_or_pre_money": "5000000", "source_url": "https://example.com/x", "notes": "",
    "stage": "seed", "sector": "software",
}  # fmt: skip


@pytest.mark.parametrize(
    ("change", "fragment"),
    [
        ({"company_id": ""}, "missing company_id"),
        ({"company_id": "99"}, "unknown company_id"),
        ({"company_id": "abc"}, "not an integer"),
        ({"round_date": "01/02/2024"}, "YYYY-MM-DD"),
        ({"round_date": "2030-01-01"}, "future"),
        ({"instrument": "equity"}, "safe or priced"),
        ({"amount": "-5"}, "must be positive"),
        ({"amount": "lots"}, "not a number"),
        ({"cap_or_pre_money": "0"}, "must be positive"),
        ({"source_url": ""}, "missing source_url"),
        ({"source_url": "my notes"}, r"http\(s\) link"),
        ({"source_url": "synthetic://x"}, r"http\(s\) link"),
        ({"stage": "mezzanine"}, "unknown stage"),
        ({"sector": "crypto"}, "unknown sector"),
    ],
)
def test_validate_row_rejects(change: dict[str, str], fragment: str) -> None:
    with pytest.raises(ValueError, match=fragment):
        labeled.validate_row({**GOOD, **change}, load_config(), {1}, False, TODAY)


def test_validate_row_accepts_good_row_and_normalizes() -> None:
    row = {**GOOD, "amount": "$1,000,000", "instrument": "PRICED", "stage": "", "sector": ""}
    clean = labeled.validate_row(row, load_config(), {1}, False, TODAY)
    assert clean["amount"] == "1000000" and clean["instrument"] == "priced"
    assert clean["stage"] is None


def test_duplicate_rows_rejected(tmp_path: Path) -> None:
    path = tmp_path / "l.csv"
    line = ",".join(GOOD.values())
    path.write_text(",".join(GOOD) + f"\n{line}\n{line}\n")
    conn = db_with_companies(1)
    report = labeled.load_labeled_csv(conn, path, load_config(), today=TODAY)
    assert report.loaded == 1 and report.rejected[0][0] == 3


def test_missing_header_columns(tmp_path: Path) -> None:
    path = tmp_path / "l.csv"
    path.write_text("company_id,round_date\n1,2024-01-01\n")
    report = labeled.load_labeled_csv(db_with_companies(1), path, load_config(), today=TODAY)
    assert report.loaded == 0 and "header is missing" in report.rejected[0][1]


# -------------------------------------------------------------- backtest

# (predicted, actual) per scored round, derived by hand from the fixture with the baseline
# using post money for priced rounds and the cap for SAFEs.
EXPECTED = [
    (5e6, 20e6), (25e6, 50e6),  # company 1
    (5e6, 8e6),  # company 2: safe cap then priced
    (10e6, 6e6),  # company 3: down round
    (7.5e6, 16e6), (20e6, 20e6),  # company 5
    (6e6, 10e6),  # company 6
    (5e6, 5e6),  # company 7: exact
]  # fmt: skip


def test_baseline_metrics_match_hand_computation() -> None:
    result = backtest.run_backtest(loaded_rounds(), BaselineLastRound("post_money"))
    got = sorted((p.predicted, p.actual) for p in result.predictions)
    assert got == sorted(EXPECTED)
    errors = sorted(abs(math.log(p / a)) for p, a in EXPECTED)
    assert result.overall.n == 8
    assert result.overall.median_abs_log_error == pytest.approx((errors[3] + errors[4]) / 2)
    assert result.overall.median_abs_log_error == pytest.approx(math.log(5 / 3))
    assert result.overall.share_within_25pct == pytest.approx(2 / 8)


def test_single_round_company_is_never_scored() -> None:
    result = backtest.run_backtest(loaded_rounds(), BaselineLastRound())
    assert 4 not in {p.company_id for p in result.predictions}


def test_pre_money_basis_differs() -> None:
    post = backtest.run_backtest(loaded_rounds(), BaselineLastRound("post_money"))
    pre = backtest.run_backtest(loaded_rounds(), BaselineLastRound("pre_money"))
    assert post.overall != pre.overall


def test_breakdown_by_stage_sector_instrument() -> None:
    result = backtest.run_backtest(loaded_rounds(), BaselineLastRound())
    by_stage = result.by_stage()
    assert by_stage["unlabeled"].n == 1
    assert by_stage["series_a"].n == 3 and by_stage["seed"].n == 3
    assert result.by_sector()["software"].n == 3
    assert result.by_instrument()["safe"].n == 1  # company 6 second round
    assert "median abs log error" in backtest.format_result(result)


# ----------------------------------------------------------- no lookahead


class SpyModel:
    name = "spy"

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[LabeledRound, ...], Target]] = []
        self.fitted_on: list[LabeledRound] | None = None

    def fit(self, train) -> None:
        self.fitted_on = list(train)

    def predict(self, history, target):
        self.calls.append((tuple(history), target))
        return 1.0


def test_history_only_contains_strictly_earlier_rounds_of_same_company() -> None:
    spy = SpyModel()
    backtest.run_backtest(loaded_rounds(), spy)
    assert spy.calls
    for history, target in spy.calls:
        assert history
        assert all(h.round_date < target.round_date for h in history)
        assert all(h.company_id == target.company_id for h in history)
        assert list(history) == sorted(history, key=lambda h: h.round_date)


def test_target_carries_no_value_or_amount() -> None:
    names = {f.name for f in dataclasses.fields(Target)}
    assert names == {"company_id", "round_date", "stage", "sector"}


def test_changing_future_values_does_not_change_earlier_predictions() -> None:
    rounds = loaded_rounds()
    base = backtest.run_backtest(rounds, BaselineLastRound())
    perturbed = [
        replace(r, value=r.value * 1000, amount=r.amount * 1000)
        if r.company_id == 1 and r.round_date >= date(2024, 1, 1)
        else r
        for r in rounds
    ]
    after = backtest.run_backtest(perturbed, BaselineLastRound())
    key = lambda p: (p.company_id, p.round_date)  # noqa: E731
    b = {key(p): p.predicted for p in base.predictions}
    a = {key(p): p.predicted for p in after.predictions}
    assert a == b  # the perturbed round is only ever a target, never history for anything


def test_same_day_rounds_are_not_each_others_history() -> None:
    day = date(2024, 1, 1)
    mk = lambda i, v: LabeledRound(i, 1, day, "priced", 1.0, v, None, None)  # noqa: E731
    spy = SpyModel()
    result = backtest.run_backtest([mk(1, 10.0), mk(2, 20.0)], spy)
    assert spy.calls == [] and result.overall.n == 0


def test_split_fits_only_on_rounds_before_test_start() -> None:
    spy = SpyModel()
    start = date(2023, 1, 1)
    result = backtest.run_backtest(loaded_rounds(), spy, test_start=start)
    assert spy.fitted_on and all(r.round_date < start for r in spy.fitted_on)
    assert all(p.round_date >= start for p in result.predictions)
    # targets in the test window may use earlier same company rounds, including pre split
    assert any(h.round_date < start for hist, _ in spy.calls for h in hist)


def test_save_backtest_persists() -> None:
    conn = storage.connect(":memory:")
    result = backtest.run_backtest(loaded_rounds(), BaselineLastRound())
    backtest.save_backtest(conn, result)
    row = conn.execute("SELECT * FROM backtests").fetchone()
    assert row["model"] == "baseline" and row["n_predictions"] == 8
