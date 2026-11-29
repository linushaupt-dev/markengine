"""Add engine levers one at a time, then judge the result once on rounds not used to choose.

The split is by time, in three parts: training rounds, then selection rounds (levers are
kept or rejected here), then final test rounds (the verdict comes from here only). Lever
choice never sees the final test rounds. No lever is kept on in sample evidence.
"""

from __future__ import annotations

import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from statistics import NormalDist

from markengine.backtest import (
    BacktestResult,
    BaselineLastRound,
    LabeledRound,
    Metrics,
    run_backtest,
)
from markengine.config import Config, Levers
from markengine.engine import Engine
from markengine.signals import NullSignal, Signal

LEVER_ORDER = ("drift_index", "range_widening", "signal")
# The verdict rule, fixed in code so it is not adjusted after seeing a result.
# "beats baseline" needs ALL of these on the final test:
#   1. at least min_test_n predictions,
#   2. lower median absolute log error and a share within 25 percent that is not lower,
#   3. the whole two sided CONFIDENCE bootstrap interval for the error change below zero,
#      resampling whole companies because rounds of one company are not independent.
CONFIDENCE = 0.95
N_BOOT = 10_000
BEATS = "beats baseline"
NOT_SHOWN = "not shown to beat baseline"
DOES_NOT_BEAT = "does not beat baseline"
NO_VERDICT = "no verdict"


def choose_test_start(rounds: Sequence[LabeledRound], fraction: float) -> date | None:
    """Date at which the latest `fraction` of scoreable target rounds begins."""
    first_date: dict[int, date] = {}
    for r in rounds:
        if r.company_id not in first_date or r.round_date < first_date[r.company_id]:
            first_date[r.company_id] = r.round_date
    targets = sorted(r.round_date for r in rounds if r.round_date > first_date[r.company_id])
    if not targets:
        return None
    return targets[min(len(targets) - 1, int(len(targets) * (1 - fraction)))]


def choose_select_start(
    rounds: Sequence[LabeledRound],
    test_start: date,
    selection_fraction: float,
    test_fraction: float,
) -> date | None:
    """Date at which the selection window begins. It ends where the final test begins.
    Sized as selection_fraction / (1 - test_fraction) of the scoreable rounds before it."""
    first_date: dict[int, date] = {}
    for r in rounds:
        if r.company_id not in first_date or r.round_date < first_date[r.company_id]:
            first_date[r.company_id] = r.round_date
    before = sorted(
        r.round_date
        for r in rounds
        if first_date[r.company_id] < r.round_date < test_start
    )
    if not before:
        return None
    share = selection_fraction / (1 - test_fraction)
    return before[min(len(before) - 1, int(len(before) * (1 - share)))]


@dataclass(frozen=True)
class Step:
    lever: str
    levers: Levers
    result: BacktestResult
    previous: Metrics
    kept: bool
    reason: str


@dataclass
class LadderResult:
    test_start: date | None
    n_rounds: int
    n_train_rounds: int
    baseline: BacktestResult | None
    steps: list[Step] = field(default_factory=list)
    final: BacktestResult | None = None
    final_levers: Levers = Levers()
    select_start: date | None = None
    n_selection: int = 0
    selection_baseline: BacktestResult | None = None
    verdict: str = NO_VERDICT
    verdict_reason: str = ""
    bootstrap_ci: tuple[float, float] | None = None


def nominal_coverage(z: float) -> float:
    return 2 * NormalDist().cdf(z) - 1


def _improves_point(new: Metrics, old: Metrics) -> bool:
    return (
        new.median_abs_log_error is not None
        and old.median_abs_log_error is not None
        and new.median_abs_log_error < old.median_abs_log_error
        and (new.share_within_25pct or 0) >= (old.share_within_25pct or 0)
    )


def _improves_calibration(new: Metrics, old: Metrics, nominal: float) -> bool:
    if new.coverage is None or old.coverage is None:
        return False
    return abs(new.coverage - nominal) < abs(old.coverage - nominal)


def paired_bootstrap_ci(
    engine: BacktestResult,
    baseline: BacktestResult,
    n_boot: int = N_BOOT,
    seed: int = 0,
    confidence: float = CONFIDENCE,
) -> tuple[float, float] | None:
    """Percentile interval for (engine median abs log error - baseline median abs log
    error). Whole companies are resampled with replacement, keeping the two models paired.
    Negative means the engine is better. None with fewer than two companies."""
    base = {(p.company_id, p.round_date): p.log_error for p in baseline.predictions}
    by_company: dict[int, list[tuple[float, float]]] = {}
    for p in engine.predictions:
        key = (p.company_id, p.round_date)
        if key in base:
            by_company.setdefault(p.company_id, []).append((p.log_error, base[key]))
    clusters = [by_company[c] for c in sorted(by_company)]
    if len(clusters) < 2:
        return None
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        sample = [pair for _ in clusters for pair in clusters[rng.randrange(len(clusters))]]
        diffs.append(
            statistics.median(a for a, _ in sample) - statistics.median(b for _, b in sample)
        )
    diffs.sort()
    tail = (1 - confidence) / 2
    return diffs[int(tail * n_boot)], diffs[int((1 - tail) * n_boot) - 1]


def run_ladder(
    rounds: Sequence[LabeledRound],
    config: Config,
    test_start: date | None = None,
    signal: Signal | None = None,
    select_start: date | None = None,
) -> LadderResult:
    signal = signal or NullSignal()
    split = test_start or choose_test_start(rounds, config.test_fraction)
    out = LadderResult(
        test_start=split,
        n_rounds=len(rounds),
        n_train_rounds=sum(1 for r in rounds if split and r.round_date < split),
        baseline=None,
    )
    if split is None:
        out.verdict_reason = "no company has two or more labeled rounds, nothing to score"
        return out

    sel_start = select_start or choose_select_start(
        rounds, split, config.selection_fraction, config.test_fraction
    )
    if sel_start is not None and sel_start >= split:
        raise ValueError("the selection window must start before the final test window")
    out.select_start = sel_start
    out.n_train_rounds = sum(1 for r in rounds if r.round_date < (sel_start or split))

    # Choose levers using only rounds dated before the final test window.
    pre_test = [r for r in rounds if r.round_date < split]
    nominal = nominal_coverage(config.engine.z)
    current = Levers()
    if sel_start is not None:
        out.selection_baseline = run_backtest(
            pre_test, BaselineLastRound(config.baseline_value_basis), sel_start
        )
        current_sel = run_backtest(pre_test, Engine(config, current, signal), sel_start)
        out.n_selection = current_sel.overall.n
        for lever in LEVER_ORDER:
            candidate = replace(current, **{lever: True})
            result = run_backtest(pre_test, Engine(config, candidate, signal), sel_start)
            if lever == "range_widening":
                kept = _improves_calibration(result.overall, current_sel.overall, nominal)
                reason = (
                    f"coverage {_pct(current_sel.overall.coverage)} -> "
                    f"{_pct(result.overall.coverage)} against nominal {nominal:.0%}"
                )
            else:
                kept = _improves_point(result.overall, current_sel.overall)
                reason = "median abs log error and share within 25 percent on selection rounds"
            out.steps.append(Step(lever, candidate, result, current_sel.overall, kept, reason))
            if kept:
                current, current_sel = candidate, result

    # Score the chosen settings once on the final test window.
    baseline = run_backtest(rounds, BaselineLastRound(config.baseline_value_basis), split)
    out.baseline = baseline
    current_result = run_backtest(rounds, Engine(config, current, signal), split)
    out.final_levers = current
    out.final = current_result
    n_test = current_result.overall.n
    if n_test < config.min_test_n:
        out.verdict = NO_VERDICT
        out.verdict_reason = (
            f"only {n_test} final test predictions, "
            f"the minimum for a verdict is {config.min_test_n}"
        )
        return out
    out.bootstrap_ci = paired_bootstrap_ci(current_result, baseline)
    point = _improves_point(current_result.overall, baseline.overall)
    interval_below_zero = out.bootstrap_ci is not None and out.bootstrap_ci[1] < 0
    if point and interval_below_zero:
        out.verdict = BEATS
        out.verdict_reason = (
            "lower median abs log error, share within 25 percent not lower, and the whole "
            f"{CONFIDENCE:.0%} interval for the error change is below zero"
        )
    elif point:
        out.verdict = NOT_SHOWN
        out.verdict_reason = (
            f"the point estimate is better but the {CONFIDENCE:.0%} interval includes zero, "
            "so the difference could be chance"
        )
    else:
        out.verdict = DOES_NOT_BEAT
        out.verdict_reason = (
            "no lever was kept on the selection rounds, so the engine equals the baseline"
            if not any(s.kept for s in out.steps)
            else "the kept levers did not lower final test median abs log error "
            "without hurting hit rate"
        )
    return out


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def _num(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def _metrics_row(label: str, m: Metrics) -> str:
    return f"| {label} | {m.n} | {_num(m.median_abs_log_error)} | {_pct(m.share_within_25pct)} |"


def _delta(new: float | None, old: float | None) -> str:
    if new is None or old is None:
        return "n/a"
    return f"{new - old:+.3f}"


SELECTION_BIAS_NOTE = """\
## Selection bias, read before trusting any number

Any sample built from public valuations is not a random sample of early stage companies.
Treat early results with suspicion.

* **Survivors disclose.** A company has a public price when it raised successfully, filed
  a Form C or Form D that someone could price, or announced a round. Companies that stalled,
  shut down or sold cheaply rarely have a next round, so they never become a scored
  prediction. The backtest only scores companies that raised again.
* **Next rounds skew up.** Among companies that do raise again, the observed next round is
  more often an up round than in the full population, and down rounds and bridge terms are
  disclosed less often. A model that assumes growth can look good here and still overstate the
  value of the typical company, which has no next round at all.
* **The drift index inherits the same bias.** It is fitted on consecutive rounds of these
  same surviving companies, so a positive drift is partly an artefact of who is in the sample.
* **Disclosed prices are not always market prices.** Crowdfunding issuers set their own price,
  and a SAFE cap is an issuer chosen ceiling, not a priced valuation. Rounds found through
  Form C describe crowdfunded companies, which differ from venture backed ones.
* **Small samples are noisy.** With few held out rounds a single company can move every
  figure. Use the bootstrap interval, and do not read a point estimate as a result.

How to read the verdict: "beats baseline" can still happen by chance, and on this sample it is
weak evidence about companies in general. "Not shown to beat baseline" means the data cannot
tell. "Does not beat baseline" is more informative, because the bias above tends to favor
the model. Neither outcome says anything about companies that never raised again.
"""


def render_report(res: LadderResult, config: Config, data_note: str) -> str:
    lines = ["# Backtest report", "", f"**Verdict: {res.verdict}**"]
    if res.verdict_reason:
        lines.append(f"\n{res.verdict_reason}.")
    lines += ["", "## Data", "", data_note, "", SELECTION_BIAS_NOTE]
    if res.baseline is None:
        lines += ["No numbers are reported because there is nothing to score.", ""]
        return "\n".join(lines)

    b = res.baseline.overall
    lines += [
        f"- labeled rounds: {res.n_rounds}",
        f"- time split: training before {res.select_start}, selection from {res.select_start} "
        f"to before {res.test_start}, final test from {res.test_start}",
        f"- training rounds: {res.n_train_rounds}",
        f"- selection predictions (used to choose levers): {res.n_selection}",
        f"- final test predictions: {b.n} (minimum for a verdict: {config.min_test_n})",
        f"- baseline value basis: {config.baseline_value_basis}",
        "",
        "## Levers, one at a time",
        "",
        "Each lever is added on top of the levers kept so far and judged on selection rounds only.",
        "The numbers in this table are selection numbers. They chose the settings, so they are "
        "not evidence of performance.",
        "",
        "| lever | median abs log error | change vs previous | within 25% | coverage | kept |",
        "|---|---|---|---|---|---|",
    ]
    if res.selection_baseline is not None:
        sb = res.selection_baseline.overall
        lines.append(
            f"| baseline (last round) | {_num(sb.median_abs_log_error)} | | "
            f"{_pct(sb.share_within_25pct)} | n/a | |"
        )
    for s in res.steps:
        m = s.result.overall
        lines.append(
            f"| + {s.lever} | {_num(m.median_abs_log_error)} | "
            f"{_delta(m.median_abs_log_error, s.previous.median_abs_log_error)} | "
            f"{_pct(m.share_within_25pct)} | {_pct(m.coverage)} | "
            f"{'yes' if s.kept else 'no'} |"
        )
    lines.append("")
    for s in res.steps:
        lines.append(f"- {s.lever}: {'kept' if s.kept else 'rejected'}, {s.reason}")
    lines.append("- The signal lever ships with a null signal only, so it cannot change any mark.")

    fin = res.final
    assert fin is not None
    on = [k for k, v in vars(res.final_levers).items() if v] or ["none"]
    lines += [
        "",
        "## Final test: chosen engine against baseline",
        "",
        f"levers kept: {', '.join(on)}",
        "",
        "| model | n | median abs log error | within 25% |",
        "|---|---|---|---|",
        _metrics_row("baseline", b),
        _metrics_row(fin.model, fin.overall),
        "",
        "change in median abs log error: "
        + _delta(fin.overall.median_abs_log_error, b.median_abs_log_error),
    ]
    if res.bootstrap_ci:
        lo, hi = res.bootstrap_ci
        note = "" if hi < 0 or lo > 0 else " (the interval includes zero: not distinguishable)"
        lines.append(
            f"\nPaired bootstrap {CONFIDENCE:.0%} interval for that change, resampling companies: "
            f"[{lo:+.3f}, {hi:+.3f}]{note}"
        )

    for title, base_groups, fin_groups in (
        ("stage", res.baseline.by_stage(), fin.by_stage()),
        ("sector", res.baseline.by_sector(), fin.by_sector()),
    ):
        lines += [
            "",
            f"## By {title}",
            "",
            "| group | n | baseline median abs log error | engine median abs log error |",
            "|---|---|---|---|",
        ]
        for key, bm in base_groups.items():
            fm = fin_groups.get(key, Metrics(0, None, None))
            base_err, eng_err = _num(bm.median_abs_log_error), _num(fm.median_abs_log_error)
            lines.append(f"| {key} | {bm.n} | {base_err} | {eng_err} |")

    grades = fin.by_grade()
    lines += [
        "",
        "## Error by grade (engine)",
        "",
        "| grade | n | median abs log error |",
        "|---|---|---|",
    ]
    lines += [f"| {g} | {m.n} | {_num(m.median_abs_log_error)} |" for g, m in grades.items()]

    lines += [
        "",
        "## Caveats",
        "",
        "- Sigma by stage and the Form D sold fractions are placeholders in config/model.yaml, "
        "not fitted values.",
        "- Labeled SAFE rounds carry a cap, not a priced valuation, and are scored as given.",
        "- Small held out sets make every number here noisy. Read the interval above.",
        "",
    ]
    return "\n".join(lines)
