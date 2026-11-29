import math
import random
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pytest

from markengine import backtest, cli, inference, ladder, storage
from markengine.backtest import BaselineLastRound, LabeledRound, Metrics, Target
from markengine.config import Bucket, Levers, load_config
from markengine.engine import CompanyStatus, Engine, grade_for

CONFIG = load_config()
D0 = date(2023, 1, 1)


def rnd(i: int, company: int, day: date, value: float, stage="seed", sector="software"):
    """SYNTHETIC safe round: round_value is just the cap, which keeps the math exact."""
    return LabeledRound(i, company, day, "safe", 1.0, value, stage, sector)


def growth_rounds(
    n_companies: int, growth: float, per_company: int = 4, gap_days: int = 365
) -> list[LabeledRound]:
    rounds, i = [], 0
    for c in range(1, n_companies + 1):
        start = date(2018, 1, 1) + timedelta(days=17 * c)
        for k in range(per_company):
            i += 1
            rounds.append(rnd(i, c, start + timedelta(days=gap_days * k), 1e6 * growth**k))
    return rounds


def small_min(n: int = 5):
    return replace(CONFIG, min_test_n=n)


# ------------------------------------------------------------- grade, range


@pytest.mark.parametrize(
    ("quality", "months", "expected"),
    [
        ("disclosed", 0, "A"), ("disclosed", 12, "A"), ("disclosed", 12.1, "B"),
        ("disclosed", 30, "C"), ("disclosed", 40, "D"),
        ("inferred", 3, "B"), ("inferred", 20, "C"), ("inferred", 60, "D"),
        ("unknown", 0, "D"),
    ],
)  # fmt: skip
def test_grade_by_quality_and_age(quality: str, months: float, expected: str) -> None:
    assert grade_for(quality, months, CONFIG.engine) == expected


def test_grade_rejects_unknown_quality() -> None:
    with pytest.raises(ValueError):
        grade_for("guess", 1, CONFIG.engine)


def test_levers_off_means_value_equals_v0() -> None:
    e = Engine(CONFIG, Levers())
    m = e.mark_value(10e6, D0, D0 + timedelta(days=400), "seed", "software")
    assert m.value == 10e6 and m.drift_factor == 1.0 and m.signal_factor == 1.0
    assert m.low < m.value < m.high
    assert math.log(m.high / m.value) == pytest.approx(math.log(m.value / m.low))


def test_range_is_fixed_width_without_widening_and_grows_with_it() -> None:
    fixed = Engine(CONFIG, Levers())
    wide = Engine(CONFIG, Levers(range_widening=True))
    z, sigma = CONFIG.engine.z, CONFIG.engine.sigma_by_stage["seed"]

    def half(e: Engine, months: float) -> float:
        m = e.mark_value(1e6, D0, D0 + timedelta(days=round(months * 30.4375)), "seed", None)
        return math.log(m.high / m.value)

    assert half(fixed, 3) == pytest.approx(half(fixed, 48))
    assert half(wide, 12) == pytest.approx(z * sigma, rel=1e-3)
    assert half(wide, 48) == pytest.approx(z * sigma * 2, rel=1e-3)  # sqrt(48/12)
    assert half(wide, 3) < half(wide, 12) < half(wide, 48)


def test_sigma_comes_from_config_by_stage() -> None:
    e = Engine(CONFIG, Levers(range_widening=True))
    day = D0 + timedelta(days=365)
    early = e.mark_value(1e6, D0, day, "pre_seed", None)
    late = e.mark_value(1e6, D0, day, "series_c_plus", None)
    none = e.mark_value(1e6, D0, day, None, None)
    width = lambda m: math.log(m.high / m.low)  # noqa: E731
    assert width(early) > width(none) > width(late)


# -------------------------------------------------------------- overrides


def test_shutdown_and_acquisition_override_the_model() -> None:
    e = Engine(CONFIG, Levers(drift_index=True))
    day = D0 + timedelta(days=500)
    dead = e.mark_value(5e6, D0, day, "seed", None, status=CompanyStatus.SHUTDOWN)
    assert (dead.value, dead.low, dead.high, dead.override) == (0.0, 0.0, 0.0, "shutdown")
    sold = e.mark_value(
        5e6, D0, day, "seed", None, status=CompanyStatus.ACQUIRED, acquisition_price=9e6
    )
    assert (sold.value, sold.low, sold.high, sold.override) == (9e6, 9e6, 9e6, "acquisition")
    with pytest.raises(ValueError):
        e.mark_value(5e6, D0, day, "seed", None, status=CompanyStatus.ACQUIRED)


def test_new_round_resets_age_and_grade() -> None:
    e = Engine(CONFIG, Levers(range_widening=True))
    old = e.mark_value(5e6, D0, D0 + timedelta(days=1500), "seed", None)
    fresh = e.mark_value(8e6, D0 + timedelta(days=1500), D0 + timedelta(days=1500), "seed", None)
    assert old.grade == "D" and fresh.grade == "A" and fresh.value == 8e6


def test_as_of_before_last_round_is_an_error() -> None:
    with pytest.raises(ValueError):
        Engine(CONFIG).mark_value(1e6, D0, D0 - timedelta(days=1), None, None)


# ----------------------------------------------------------------- signal


class FixedSignal:
    def __init__(self, v: float) -> None:
        self.v = v

    def score(self, company_id: int, as_of: date) -> float:
        return self.v


@pytest.mark.parametrize(
    ("raw", "factor"),
    [(0.5, 1.05), (1.0, 1.10), (5.0, 1.10), (-9.0, 0.90), (float("nan"), 1.0), (0.0, 1.0)],
)
def test_signal_is_clamped_and_capped(raw: float, factor: float) -> None:
    e = Engine(CONFIG, Levers(signal=True), FixedSignal(raw))
    m = e.mark_value(1e6, D0, D0 + timedelta(days=100), "seed", None, company_id=1)
    assert m.signal_factor == pytest.approx(factor)
    assert m.value == pytest.approx(1e6 * factor)


def test_signal_ignored_when_lever_off() -> None:
    e = Engine(CONFIG, Levers(), FixedSignal(1.0))
    assert e.mark_value(1e6, D0, D0, "seed", None, company_id=1).value == 1e6


# ------------------------------------------------------------------ drift


def test_drift_recovers_known_growth_and_predicts_it() -> None:
    e = Engine(CONFIG, Levers(drift_index=True))
    e.fit(growth_rounds(10, 2.0))
    assert e.drift_rate("seed", "software") == pytest.approx(math.log(2) * 365.25 / 365, rel=1e-6)
    hist = [rnd(1, 1, D0, 4e6)]
    got = e.predict(hist, Target(1, D0 + timedelta(days=365), "seed", "software"))
    assert got == pytest.approx(8e6, rel=1e-6)


def test_drift_shrinks_thin_groups_toward_parent() -> None:
    rounds = growth_rounds(10, 2.0)
    # one thin group: a single pair in biotech with no growth
    rounds += [
        rnd(900, 99, date(2020, 1, 1), 1e6, "seed", "biotech"),
        rnd(901, 99, date(2020, 12, 31), 1e6, "seed", "biotech"),
    ]
    e = Engine(CONFIG)
    e.fit(rounds)
    thin, thick = e.drift_rate("seed", "biotech"), e.drift_rate("seed", "software")
    assert 0 < thin < thick  # pulled toward the stage rate, not to zero
    assert e.drift_rate("series_b", "software") == e.drift_rate(None, None)  # unseen: global


def test_fit_on_nothing_means_zero_drift() -> None:
    e = Engine(CONFIG, Levers(drift_index=True))
    e.fit([])
    assert e.drift_rate("seed", "software") == 0.0


def test_all_levers_off_equals_baseline_exactly() -> None:
    rounds = growth_rounds(8, 1.7)
    base = backtest.run_backtest(rounds, BaselineLastRound(CONFIG.baseline_value_basis))
    eng = backtest.run_backtest(rounds, Engine(CONFIG, Levers()))
    assert [p.predicted for p in base.predictions] == [p.predicted for p in eng.predictions]


# ---------------------------------------------------------- no lookahead


def test_fit_never_sees_rounds_on_or_after_the_split() -> None:
    rounds = growth_rounds(12, 1.5)
    split = ladder.choose_test_start(rounds, 0.3)
    assert split is not None
    wild = [replace(r, value=r.value * 1e4) if r.round_date >= split else r for r in rounds]
    a, b = Engine(CONFIG, Levers(drift_index=True)), Engine(CONFIG, Levers(drift_index=True))
    backtest.run_backtest(rounds, a, split)
    backtest.run_backtest(wild, b, split)
    assert a.drift_rate("seed", "software") == b.drift_rate("seed", "software")


def test_engine_prediction_ignores_the_future() -> None:
    rounds = growth_rounds(6, 1.5)
    e = Engine(CONFIG, Levers(drift_index=True, range_widening=True))
    base = backtest.run_backtest(rounds, e)
    last_ids = {max((r for r in rounds if r.company_id == c), key=lambda r: r.round_date).id
                for c in range(1, 7)}  # fmt: skip
    wild = [replace(r, value=r.value * 99) if r.id in last_ids else r for r in rounds]
    after = backtest.run_backtest(
        wild, Engine(CONFIG, Levers(drift_index=True, range_widening=True))
    )
    key = lambda p: (p.company_id, p.round_date)  # noqa: E731
    b = {key(p): (p.predicted, p.low, p.high) for p in base.predictions}
    a = {key(p): (p.predicted, p.low, p.high) for p in after.predictions}
    last_dates = {(r.company_id, r.round_date) for r in rounds if r.id in last_ids}
    assert {k: v for k, v in a.items() if k not in last_dates} == {
        k: v for k, v in b.items() if k not in last_dates
    }  # fmt: skip


# ----------------------------------------------------------------- ladder


def test_choose_test_start_is_a_target_date() -> None:
    rounds = growth_rounds(10, 1.0)
    split = ladder.choose_test_start(rounds, 0.3)
    targets = [
        r.round_date for r in rounds if r.round_date > date(2018, 1, 1) + timedelta(days=170)
    ]
    assert split in {r.round_date for r in rounds}
    assert ladder.choose_test_start([rnd(1, 1, D0, 1e6)], 0.3) is None
    assert targets  # sanity


def test_ladder_keeps_drift_when_growth_is_real_and_beats_baseline() -> None:
    res = ladder.run_ladder(growth_rounds(14, 2.0), small_min())
    drift = res.steps[0]
    assert drift.lever == "drift_index" and drift.kept
    assert res.final_levers.drift_index
    assert res.verdict == ladder.BEATS
    assert res.final.overall.median_abs_log_error < 1e-6
    assert res.baseline.overall.median_abs_log_error == pytest.approx(math.log(2))
    assert res.bootstrap_ci and res.bootstrap_ci[1] < 0


def test_ladder_rejects_drift_when_values_are_flat() -> None:
    res = ladder.run_ladder(growth_rounds(14, 1.0), small_min())
    assert not res.steps[0].kept
    assert res.verdict == ladder.DOES_NOT_BEAT
    assert not any(vars(res.final_levers).values())


def test_null_signal_lever_is_never_kept() -> None:
    res = ladder.run_ladder(growth_rounds(14, 2.0), small_min())
    sig = next(s for s in res.steps if s.lever == "signal")
    assert not sig.kept
    assert sig.result.overall.median_abs_log_error == pytest.approx(
        sig.previous.median_abs_log_error
    )


def test_range_widening_kept_when_error_grows_with_age() -> None:
    rng = random.Random(1)
    rounds, i = [], 0
    for c in range(1, 61):
        start = date(2010, 1, 1) + timedelta(days=11 * c)
        v = 1e7
        for k in range(3):
            i += 1
            rounds.append(rnd(i, c, start + timedelta(days=1096 * k), v))
            v *= math.exp(rng.gauss(0, 0.9 * math.sqrt(3)))  # 36 month gap
    res = ladder.run_ladder(rounds, small_min(10))
    widen = next(s for s in res.steps if s.lever == "range_widening")
    assert widen.kept
    nominal = ladder.nominal_coverage(CONFIG.engine.z)
    assert abs(widen.result.overall.coverage - nominal) < abs(widen.previous.coverage - nominal)
    # widening never changes the point estimate
    assert widen.result.overall.median_abs_log_error == pytest.approx(
        widen.previous.median_abs_log_error
    )


def test_calibration_rule_directly() -> None:
    near, far = Metrics(10, 0.1, 0.5, 0.78), Metrics(10, 0.1, 0.5, 0.40)
    assert ladder._improves_calibration(near, far, 0.8)
    assert not ladder._improves_calibration(far, near, 0.8)
    assert not ladder._improves_calibration(near, near, 0.8)
    assert not ladder._improves_calibration(Metrics(1, 0.1, 0.5), near, 0.8)


def test_too_few_held_out_rounds_gives_no_verdict() -> None:
    res = ladder.run_ladder(growth_rounds(3, 2.0), CONFIG)  # default minimum is 20
    assert res.verdict == ladder.NO_VERDICT and "minimum" in res.verdict_reason


def test_no_labeled_data_gives_no_verdict_and_no_numbers() -> None:
    res = ladder.run_ladder([], CONFIG)
    assert res.verdict == ladder.NO_VERDICT and res.baseline is None
    text = ladder.render_report(res, CONFIG, "The labeled_rounds table is empty.")
    assert "**Verdict: no verdict**" in text and "nothing to score" in text
    assert "median abs log error" not in text


def test_report_contents() -> None:
    res = ladder.run_ladder(growth_rounds(14, 2.0), small_min())
    text = ladder.render_report(res, small_min(), "14 labeled rounds, test data")
    assert text.startswith("# Backtest report\n\n**Verdict: beats baseline**")
    for needle in ("## Levers, one at a time", "+ drift_index", "## By stage", "## By sector",
                   "Paired bootstrap", "## Error by grade", "## Caveats"):  # fmt: skip
        assert needle in text


def test_bootstrap_is_deterministic() -> None:
    rounds = growth_rounds(14, 2.0)
    split = ladder.choose_test_start(rounds, 0.3)
    eng = backtest.run_backtest(rounds, Engine(CONFIG, Levers(drift_index=True)), split)
    base = backtest.run_backtest(rounds, BaselineLastRound(), split)
    assert ladder.paired_bootstrap_ci(eng, base) == ladder.paired_bootstrap_ci(eng, base)


# --------------------------------------------------------------- CLI / config


def test_cli_engine_backtest_on_empty_db_writes_honest_report(tmp_path: Path) -> None:
    out = tmp_path / "r.md"
    code = cli.main(
        ["--db", str(tmp_path / "x.db"), "backtest", "--model", "engine", "--report-out", str(out)]
    )
    assert code == 0
    text = out.read_text()
    assert "**Verdict: no verdict**" in text and "No real labeled data" in text
    conn = storage.connect(tmp_path / "x.db")
    assert conn.execute("SELECT COUNT(*) FROM backtests").fetchone()[0] == 0


def test_default_config_has_levers_off_and_valid_buckets() -> None:
    assert CONFIG.engine.levers == Levers()
    assert CONFIG.inference_buckets[-1].max_amount is None


def test_config_rejects_unsorted_buckets(tmp_path: Path) -> None:
    bad = tmp_path / "m.yaml"
    bad.write_text(
        "stages: [seed]\nsectors: [other]\ninference:\n  buckets:\n"
        "    - {max_amount: 5, sold_fraction: 0.2}\n    - {max_amount: 1, sold_fraction: 0.2}\n"
    )
    with pytest.raises(ValueError, match="sorted"):
        load_config(bad)


# ---------------------------------------------------------------- inference

BUCKETS = (Bucket(1_000_000, 0.20), Bucket(10_000_000, 0.10), Bucket(None, 0.05))


@pytest.mark.parametrize(
    ("sold", "post"),
    [
        (500_000, 2_500_000),
        (1_000_000, 5_000_000),
        (2_000_000, 20_000_000),
        (30_000_000, 600_000_000),
    ],
)
def test_infer_post_money_uses_bucket_fraction(sold: float, post: float) -> None:
    assert inference.infer_post_money(sold, BUCKETS) == pytest.approx(post)


@pytest.mark.parametrize("bad", [None, 0, -5])
def test_infer_post_money_never_guesses(bad) -> None:
    assert inference.infer_post_money(bad, BUCKETS) is None


def test_inference_with_no_buckets_returns_none() -> None:
    assert inference.infer_post_money(1_000_000, ()) is None


@pytest.mark.parametrize(
    ("invested", "cap", "pre", "expected"),
    [(100_000, 5e6, 10e6, 200_000), (100_000, 5e6, 5e6, 100_000), (100_000, 5e6, 2e6, 100_000)],
)
def test_safe_position_value(invested: float, cap: float, pre: float, expected: float) -> None:
    assert inference.safe_position_value(invested, cap, pre) == pytest.approx(expected)


def test_safe_position_value_validates() -> None:
    with pytest.raises(ValueError):
        inference.safe_position_value(100, 0, 5e6)


def test_report_always_carries_the_selection_bias_note() -> None:
    empty = ladder.render_report(ladder.run_ladder([], CONFIG), CONFIG, "no data")
    full = ladder.render_report(
        ladder.run_ladder(growth_rounds(14, 2.0), small_min()), small_min(), "test data"
    )
    for text in (empty, full):
        assert "## Selection bias, read before trusting any number" in text
        assert "Treat early results with suspicion" in text
        assert "Survivors disclose" in text
        assert "—" not in text and "–" not in text
    # the note comes before any numbers
    assert full.index("Selection bias") < full.index("## Levers, one at a time")


# ------------------------------------------------- selection and final test split


def test_final_test_rounds_cannot_change_which_levers_are_kept() -> None:
    rounds = growth_rounds(14, 2.0)
    clean = ladder.run_ladder(rounds, small_min())
    split = clean.test_start
    assert split is not None and clean.select_start is not None and clean.select_start < split
    wild = [replace(r, value=r.value * 1e-3) if r.round_date >= split else r for r in rounds]
    changed = ladder.run_ladder(wild, small_min())
    assert (changed.select_start, changed.test_start) == (clean.select_start, split)
    assert changed.final_levers == clean.final_levers
    assert [s.kept for s in changed.steps] == [s.kept for s in clean.steps]
    assert all(p.round_date < split for s in clean.steps for p in s.result.predictions)
    assert all(p.round_date >= split for p in clean.final.predictions)


def test_selection_window_must_start_before_the_final_test() -> None:
    rounds = growth_rounds(10, 2.0)
    split = ladder.choose_test_start(rounds, 0.3)
    with pytest.raises(ValueError, match="selection window"):
        ladder.run_ladder(rounds, small_min(), test_start=split, select_start=split)


# ------------------------------------------------------------------ verdict rule


@pytest.mark.parametrize(
    ("interval", "verdict"),
    [
        ((-0.30, -0.01), ladder.BEATS),
        ((-0.30, 0.00), ladder.NOT_SHOWN),
        ((-0.30, 0.20), ladder.NOT_SHOWN),
        (None, ladder.NOT_SHOWN),
    ],
)
def test_beats_needs_the_whole_interval_below_zero(monkeypatch, interval, verdict) -> None:
    monkeypatch.setattr(ladder, "paired_bootstrap_ci", lambda *a, **k: interval)
    assert ladder.run_ladder(growth_rounds(14, 2.0), small_min()).verdict == verdict


def test_interval_alone_is_not_enough(monkeypatch) -> None:
    monkeypatch.setattr(ladder, "paired_bootstrap_ci", lambda *a, **k: (-0.3, -0.1))
    flat = ladder.run_ladder(growth_rounds(14, 1.0), small_min())
    assert flat.verdict == ladder.DOES_NOT_BEAT


def _result(errors: list[tuple[int, int, float]]) -> backtest.BacktestResult:
    preds = [
        backtest.Prediction(
            company, D0 + timedelta(days=k), "safe", None, None, math.exp(err), 1.0
        )
        for company, k, err in errors
    ]
    return backtest.BacktestResult("x", None, preds)


def test_bootstrap_resamples_companies_not_rows() -> None:
    one = [(c, 0, 0.1 * c) for c in range(1, 9)]
    worse = [(c, 0, 0.1 * c + (0.3 if c % 2 else -0.3 if c > 2 else 0.0)) for c, _, _ in one]
    many = [(c, k, e) for c, _, e in one for k in range(5)]
    many_worse = [(c, k, e) for c, _, e in worse for k in range(5)]
    small = ladder.paired_bootstrap_ci(_result(worse), _result(one), n_boot=2000)
    copied = ladder.paired_bootstrap_ci(_result(many_worse), _result(many), n_boot=2000)
    assert small == pytest.approx(copied)  # repeating a company's rows adds no evidence
    single = [(1, k, 0.1) for k in range(20)]
    assert ladder.paired_bootstrap_ci(_result(single), _result(single)) is None
