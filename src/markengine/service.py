"""Operations behind the REST API and the MCP server. One code path for both."""

from __future__ import annotations

import math
import random
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from markengine import archive, inference, storage
from markengine.backtest import LabeledRound, round_value
from markengine.config import Config
from markengine.engine import GRADES, CompanyStatus, Engine, MarkResult
from markengine.schemas import (
    EvidenceItem,
    IndexOut,
    MarkOut,
    OtherSource,
    PositionOut,
    PositionsIn,
    PositionsOut,
    Range,
    RoundOut,
    RoundsOut,
    SimulationIn,
    SimulationOut,
)
from markengine.signals import Signal

DAYS_PER_MONTH = 30.4375


class NotFoundError(LookupError):
    pass


class NoEvidenceError(LookupError):
    """The company exists but there is nothing to base a mark on."""


@dataclass
class _Basis:
    v0: float
    last_round_date: date
    stage: str | None
    sector: str | None
    quality: str
    source: str  # labeled or form_d
    evidence: list[EvidenceItem]
    notes: list[str] = field(default_factory=list)
    detail: dict[str, object] = field(default_factory=dict)
    others: list[OtherSource] = field(default_factory=list)
    mixed_securities: bool = False  # the Form D used here offers equity and debt


MIXED_SECURITIES_WARNING = (
    "WARNING: the Form D filing used for this mark includes both equity and debt. The whole "
    "amount sold was used to infer the value, and that amount may include debt, so the value "
    "can be distorted."
)


def _basis_notes(basis: _Basis | None, override: str | None) -> list[str]:
    """Notes about the basis of a mark. The mixed securities warning is left out when a company
    event overrides the model, because the value then does not come from the filing."""
    if basis is None:
        return []
    if basis.mixed_securities and override is None:
        return [MIXED_SECURITIES_WARNING, *basis.notes]
    return list(basis.notes)


@dataclass
class _Prepared:
    company_id: int
    company_name: str
    valuation_date: date
    engine: Engine
    basis: _Basis | None
    event: sqlite3.Row | None


def _worst_grade(grades: list[str]) -> str | None:
    return max(grades, key=GRADES.index) if grades else None


def _dedupe(items: list[EvidenceItem]) -> list[EvidenceItem]:
    seen: set[tuple[str, str | None, str]] = set()
    out: list[EvidenceItem] = []
    for it in items:
        key = (it.kind, it.url, it.description)
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out


def _percentile(sorted_vals: list[float], q: float) -> float:
    pos = q * (len(sorted_vals) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


class MarkService:
    def __init__(
        self,
        conn: sqlite3.Connection,
        config: Config,
        signal: Signal | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.conn = conn
        self.config = config
        self.signal = signal
        self.clock = clock

    # ----------------------------------------------------------- evidence
    def _company(self, company_id: int) -> sqlite3.Row:
        row = self.conn.execute("SELECT * FROM companies WHERE id = ?", (company_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"unknown company {company_id}")
        return row

    @staticmethod
    def _labeled_obj(r: sqlite3.Row) -> LabeledRound:
        return LabeledRound(
            r["id"], r["company_id"], date.fromisoformat(r["round_date"]), r["instrument"],
            float(r["amount"]), float(r["cap_or_pre_money"]), r["stage"], r["sector"],
        )  # fmt: skip

    def _labeled_rows(self, company_id: int, as_of: date) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM labeled_rounds WHERE company_id = ? AND round_date <= ? "
            "ORDER BY round_date, id",
            (company_id, as_of.isoformat()),
        ).fetchall()

    def _form_d_rows(self, company_id: int, as_of: date) -> list[dict[str, object]]:
        return storage.rounds_as_of(self.conn, company_id, as_of)

    def _form_d_value(self, r: dict[str, object]) -> tuple[float | None, list[str]]:
        """Inferred post money (or None) and the reasons it is missing or doubtful."""
        flags: list[str] = []
        if not r["is_operating_candidate"]:
            flags.append(f"not_operating_candidate:{r['reason']}")
        types = [t for t in str(r["security_types"] or "").split(",") if t]
        if "equity" not in types:
            flags.append("no_equity_security")
        elif "debt" in types:
            flags.append("mixed_security_types")  # amount sold may include debt
        if r["instrument_hint"] != "unknown":
            flags.append(f"instrument_{r['instrument_hint']}")
        if r["amount_sold_flag"]:
            flags.append(f"amount_{r['amount_sold_flag']}")
        sold = None if r["amount_sold"] is None else float(r["amount_sold"])
        if sold is None and not r["amount_sold_flag"]:
            flags.append("amount_missing")
        if sold is not None and sold <= 0:
            flags.append("no_amount_sold")
        if not r["chain_complete"]:
            flags.append("amendment_chain_incomplete")
        value = inference.infer_post_money(sold, self.config.inference_buckets)
        if value is None and sold is not None and sold > 0:
            flags.append("no_inference_bucket")
        if "no_equity_security" in flags:
            value = None  # never give a debt or option only offering an equity value
        return value, flags

    @staticmethod
    def _usable_form_d(flags: list[str], value: float | None) -> bool:
        blocking = ("not_operating_candidate", "instrument_", "no_equity_security")
        return value is not None and not any(f.startswith(blocking) for f in flags)

    @staticmethod
    def _relation(other: date, basis: date) -> str:
        if other > basis:
            return "dated_after_basis"
        return "same_date_as_basis" if other == basis else "dated_before_basis"

    def _other_form_d(self, r: dict[str, object], basis_date: date) -> OtherSource:
        value, flags = self._form_d_value(r)
        day = date.fromisoformat(str(r["round_date"]))
        sold = None if r["amount_sold"] is None else float(r["amount_sold"])
        return OtherSource(
            kind="form_d",
            date=day,
            relation=self._relation(day, basis_date),  # type: ignore[arg-type]
            amount=sold,
            value=value,
            flags=flags,
            evidence=EvidenceItem(
                kind="form_d",
                description=f"Form D {r['latest_accession']}, not used",
                url=r["source_url"],
                date=day,
            ),
        )

    def _other_labeled(self, row: sqlite3.Row, basis_date: date) -> OtherSource:
        lr = self._labeled_obj(row)
        return OtherSource(
            kind="labeled_round",
            date=lr.round_date,
            relation=self._relation(lr.round_date, basis_date),  # type: ignore[arg-type]
            amount=lr.amount,
            value=round_value(lr, self.config.baseline_value_basis),
            flags=[f"instrument_{lr.instrument}"],
            evidence=EvidenceItem(
                kind="labeled_round",
                description=f"another entered {lr.instrument} round, not used",
                url=row["source_url"],
                date=lr.round_date,
            ),
        )

    def _basis(self, company_id: int, as_of: date) -> _Basis | None:
        """A price you entered is always the basis. A Form D shows an amount sold, not a
        valuation, so it never replaces an entered price, however new or large it is.
        Form D evidence is used only when there is no entered price. Whatever is not used
        is returned in `others`, so disagreements stay visible."""
        labeled = self._labeled_rows(company_id, as_of)
        form_d = self._form_d_rows(company_id, as_of)  # newest first
        basis_name = self.config.baseline_value_basis
        if labeled:
            lr = self._labeled_obj(labeled[-1])
            v0 = round_value(lr, basis_name)
            ev = EvidenceItem(
                kind="labeled_round",
                description=(
                    f"{lr.instrument} round, amount {lr.amount:,.0f}, "
                    f"{'cap' if lr.instrument == 'safe' else 'pre money'} {lr.value:,.0f}"
                ),
                url=labeled[-1]["source_url"],
                date=lr.round_date,
            )
            same_day = [
                self._other_labeled(row, lr.round_date)
                for row in labeled[:-1]
                if row["round_date"] == labeled[-1]["round_date"]
            ]
            others = same_day + [self._other_form_d(r, lr.round_date) for r in form_d]
            notes: list[str] = []
            newer = sum(o.kind == "form_d" and o.relation == "dated_after_basis" for o in others)
            if newer:
                notes.append(
                    f"{newer} Form D round(s) dated after the entered price of {lr.round_date} "
                    "were not used. The mark may be out of date. If one is a new priced round, "
                    "enter it as a labeled round with a source. See other_sources."
                )
            if any(o.value != v0 for o in same_day):
                notes.append(
                    "Entered rounds on the same date disagree. The one loaded last is used. "
                    "See other_sources."
                )
            return _Basis(
                v0, lr.round_date, lr.stage, lr.sector, "disclosed", "labeled", [ev],
                notes=notes,
                detail={
                    "round_instrument": lr.instrument,
                    "value_basis": basis_name,
                    "unused_newer_form_d": [
                        o.evidence.description for o in others
                        if o.kind == "form_d" and o.relation == "dated_after_basis"
                    ],
                },
                others=others,
            )  # fmt: skip

        for i, r in enumerate(form_d):
            value, flags = self._form_d_value(r)
            if not self._usable_form_d(flags, value):
                continue
            assert value is not None
            sold = float(r["amount_sold"])
            frac = inference.sold_fraction(sold, self.config.inference_buckets)
            day = date.fromisoformat(r["round_date"])
            evidence = [
                EvidenceItem(
                    kind="form_d",
                    description=(
                        f"Form D {r['latest_accession']}: amount sold {sold:,.0f}, "
                        f"{r['investors_count'] or 0} investors"
                    ),
                    url=r["source_url"],
                    date=day,
                ),
                EvidenceItem(
                    kind="config",
                    description=(
                        f"implied post money {value:,.0f} = amount sold / sold fraction {frac}; "
                        "the fraction is a placeholder assumption in config/model.yaml"
                    ),
                ),
            ]
            others = [self._other_form_d(o, day) for j, o in enumerate(form_d) if j != i]
            notes = ["Valuation is inferred from Form D amount sold, not a disclosed price."]
            if others:
                notes.append(
                    f"{len(others)} other Form D round(s) were not used. See other_sources."
                )
            return _Basis(
                value, day, None, None, "inferred", "form_d", evidence,
                notes=notes,
                detail={"amount_sold": sold, "sold_fraction": frac,
                        "form_d_accession": r["latest_accession"]},
                others=others,
                mixed_securities="mixed_security_types" in flags,
            )  # fmt: skip
        return None

    def _engine(self, as_of: date) -> Engine:
        rows = self.conn.execute(
            "SELECT * FROM labeled_rounds WHERE round_date <= ?", (as_of.isoformat(),)
        ).fetchall()
        eng = Engine(self.config, signal=self.signal)
        eng.fit([self._labeled_obj(r) for r in rows])
        return eng

    def _prepare(self, company_id: int, as_of: date | None) -> _Prepared:
        company = self._company(company_id)
        val = as_of or self.clock().date()
        return _Prepared(
            company_id,
            company["name"],
            val,
            self._engine(val),
            self._basis(company_id, val),
            archive.latest_event(self.conn, company_id, val),
        )

    def _compute(
        self, prep: _Prepared, on: date
    ) -> tuple[MarkResult, list[EvidenceItem], _Basis | None]:
        basis, event = prep.basis, prep.event
        if basis is None and event is None:
            raise NoEvidenceError(
                f"no labeled round or usable Form D round for company {prep.company_id}"
            )
        status, price = CompanyStatus.ACTIVE, None
        evidence = list(basis.evidence) if basis else []
        if event is not None:
            status = (
                CompanyStatus.SHUTDOWN if event["kind"] == "shutdown" else CompanyStatus.ACQUIRED
            )
            price = event["price"]
            text = f"{event['kind']} on {event['event_date']}"
            if price:
                text += f", price {price:,.0f}"
            evidence.append(
                EvidenceItem(
                    kind="company_event",
                    description=text,
                    url=event["source_url"],
                    date=date.fromisoformat(event["event_date"]),
                )
            )
        if basis is not None:
            v0, last, stage, sector, quality = (
                basis.v0, basis.last_round_date, basis.stage, basis.sector, basis.quality,
            )  # fmt: skip
        else:
            assert event is not None
            v0 = float(price) if price else 0.0
            last, stage, sector, quality = (
                date.fromisoformat(event["event_date"]),
                None,
                None,
                "disclosed",
            )
        res = prep.engine.mark_value(
            v0, last, max(on, last), stage, sector, quality, prep.company_id, status, price
        )
        return res, evidence, basis

    # --------------------------------------------------------------- mark
    def mark(self, company_id: int, as_of: date | None = None, persist: bool = True) -> MarkOut:
        prep = self._prepare(company_id, as_of)
        res, evidence, basis = self._compute(prep, prep.valuation_date)
        inputs: dict[str, object] = {
            **res.as_inputs(),
            "levers": vars(prep.engine.levers),
            "baseline_value_basis": self.config.baseline_value_basis,
            "basis_source": basis.source if basis else "event_only",
            "drift_pairs_fitted": prep.engine.n_pairs,
            **(basis.detail if basis else {}),
        }
        mark_id = None
        if persist:
            mark_id = archive.record_mark(
                self.conn,
                company_id=company_id,
                valuation_date=prep.valuation_date,
                model_version=res.model_version,
                value=res.value,
                low=res.low,
                high=res.high,
                grade=res.grade,
                inputs=inputs,
                evidence=evidence,
                created_at=self.clock(),
            )
        return MarkOut(
            company_id=company_id,
            company_name=prep.company_name,
            value=res.value,
            range=Range(low=res.low, high=res.high),
            grade=res.grade,
            quality=res.quality,  # type: ignore[arg-type]
            as_of=self.clock(),
            valuation_date=prep.valuation_date,
            last_round_date=(basis.last_round_date if basis else prep.valuation_date),
            months_since_round=res.months_since_round,
            model_version=res.model_version,
            override=res.override,
            evidence=evidence,
            inputs=inputs,
            notes=_basis_notes(basis, res.override),
            other_sources=list(basis.others) if basis else [],
            archived_mark_id=mark_id,
        )

    # ------------------------------------------------------------- rounds
    def rounds(self, company_id: int, as_of: date | None = None) -> RoundsOut:
        company = self._company(company_id)
        val = as_of or self.clock().date()
        out: list[RoundOut] = []
        for r in self._labeled_rows(company_id, val):
            lr = self._labeled_obj(r)
            out.append(
                RoundOut(
                    source="labeled",
                    round_date=lr.round_date,
                    instrument=lr.instrument,
                    amount=lr.amount,
                    value=lr.value,
                    value_kind="disclosed_pre_money_or_cap",
                    stage=lr.stage,
                    sector=lr.sector,
                    usable_for_mark=True,
                    evidence=EvidenceItem(
                        kind="labeled_round",
                        description=f"labeled {lr.instrument} round",
                        url=r["source_url"],
                        date=lr.round_date,
                    ),
                )
            )
        entered = bool(self._labeled_rows(company_id, val))
        for r in self._form_d_rows(company_id, val):
            value, flags = self._form_d_value(r)
            usable = self._usable_form_d(flags, value) and not entered
            if entered:
                flags.append("not_used_entered_price_exists")
            out.append(
                RoundOut(
                    source="form_d",
                    round_date=date.fromisoformat(r["round_date"]),
                    instrument=r["instrument_hint"],
                    amount=None if r["amount_sold"] is None else float(r["amount_sold"]),
                    value=value,
                    value_kind="inferred_post_money" if value is not None else None,
                    usable_for_mark=usable,
                    flags=flags,
                    evidence=EvidenceItem(
                        kind="form_d",
                        description=f"Form D {r['latest_accession']}",
                        url=r["source_url"],
                        date=date.fromisoformat(r["round_date"]),
                    ),
                )
            )
        out.sort(key=lambda x: (x.round_date or date.min, x.source), reverse=True)
        current_range, grade = None, None
        try:
            m = self.mark(company_id, val, persist=False)
            current_range, grade = m.range, m.grade
        except NoEvidenceError:
            pass
        return RoundsOut(
            company_id=company_id,
            company_name=company["name"],
            as_of=self.clock(),
            rounds=out,
            range=current_range,
            grade=grade,
            evidence=_dedupe([r.evidence for r in out]),
        )

    # -------------------------------------------------------------- index
    def index(self, stage: str, sector: str, as_of: date | None = None) -> IndexOut:
        if stage not in self.config.stages:
            raise ValueError(f"unknown stage {stage!r}, allowed: {', '.join(self.config.stages)}")
        if sector not in self.config.sectors:
            raise ValueError(
                f"unknown sector {sector!r}, allowed: {', '.join(self.config.sectors)}"
            )
        val = as_of or self.clock().date()
        eng = self._engine(val)
        g = eng.drift_rate(stage, sector)
        n, years = eng.group_stats(stage, sector)
        cfg = self.config.engine
        thresholds = cfg.index_grade_min_pairs
        grade = next((GRADES[i] for i, t in enumerate(thresholds) if n >= t), GRADES[-1])
        sigma = cfg.sigma_by_stage.get(stage, cfg.sigma_default)
        notes = [
            "Drift is an annual log rate fitted from consecutive labeled rounds before the date."
        ]
        if eng.n_pairs == 0:
            notes.append("No labeled round pairs exist, so the index is unfitted and equals 1.0.")
        elif n == 0:
            notes.append(
                "No pairs in this stage and sector. The rate is borrowed from the stage or the "
                "global rate."
            )
        notes.append("The range uses sigma by stage, a placeholder in config/model.yaml.")
        rows = self.conn.execute(
            "SELECT * FROM labeled_rounds WHERE stage = ? AND sector = ? AND round_date <= ? "
            "ORDER BY round_date DESC, id DESC LIMIT 25",
            (stage, sector, val.isoformat()),
        ).fetchall()
        evidence = [
            EvidenceItem(
                kind="labeled_round",
                description=f"labeled {r['instrument']} round in this group",
                url=r["source_url"],
                date=date.fromisoformat(r["round_date"]),
            )
            for r in rows
        ]
        return IndexOut(
            stage=stage,
            sector=sector,
            as_of=self.clock(),
            annual_log_drift=g,
            annual_factor=math.exp(g),
            range=Range(low=math.exp(g - cfg.z * sigma), high=math.exp(g + cfg.z * sigma)),
            grade=grade,
            n_pairs=n,
            exposure_years=years,
            fitted=eng.n_pairs > 0,
            lever_enabled=cfg.levers.drift_index,
            evidence=evidence,
            notes=notes,
        )

    # ---------------------------------------------------------- positions
    def positions(self, req: PositionsIn) -> PositionsOut:
        val = req.as_of or self.clock().date()
        outs: list[PositionOut] = []
        source_notes: list[str] = []
        for p in req.positions:
            try:
                m = self.mark(p.company_id, val)
                source_notes += [f"company {p.company_id}: {n}" for n in m.notes]
            except (NotFoundError, NoEvidenceError) as exc:
                outs.append(
                    PositionOut(
                        company_id=p.company_id, kind=p.kind, invested=p.invested, error=str(exc)
                    )
                )
                continue

            def value_at(v: float, p=p, shutdown=m.override == "shutdown") -> float:
                if shutdown:
                    return 0.0
                if p.kind == "safe":
                    assert p.cap is not None
                    return inference.safe_position_value(p.invested, p.cap, v)
                assert p.ownership_fraction is not None
                return p.ownership_fraction * v

            value = value_at(m.value) if m.value > 0 else 0.0
            lo, hi = (value_at(m.range.low) if m.value > 0 else 0.0,
                      value_at(m.range.high) if m.value > 0 else 0.0)  # fmt: skip
            outs.append(
                PositionOut(
                    company_id=p.company_id,
                    kind=p.kind,
                    invested=p.invested,
                    value=value,
                    range=Range(low=min(lo, hi), high=max(lo, hi)),
                    grade=m.grade,
                    multiple=value / p.invested if p.invested > 0 else None,
                    evidence=m.evidence,
                )
            )
        valued = [o for o in outs if o.value is not None and o.range is not None]
        return PositionsOut(
            as_of=self.clock(),
            valuation_date=val,
            positions=outs,
            total_invested=sum(o.invested for o in outs),
            total_value=sum(o.value or 0.0 for o in valued),
            range=Range(
                low=sum(o.range.low for o in valued if o.range),
                high=sum(o.range.high for o in valued if o.range),
            ),
            grade=_worst_grade([o.grade for o in valued if o.grade]),
            evidence=_dedupe([e for o in outs for e in o.evidence]),
            notes=[
                "SAFE value is invested * max(1, V / cap) with V taken as the company mark, "
                "a proxy for the next priced round pre money.",
                "Equity value is ownership fraction * company mark.",
                "Total range sums position bounds. It is a wide bound, not a confidence interval.",
                *dict.fromkeys(source_notes),
                *[
                    f"position for company {o.company_id} not valued: {o.error}"
                    for o in outs
                    if o.error
                ],
            ],
        )

    # --------------------------------------------------------- simulation
    def simulate(self, req: SimulationIn) -> SimulationOut:
        prep = self._prepare(req.company_id, req.as_of)
        now_res, evidence, basis = self._compute(prep, prep.valuation_date)
        horizon = prep.valuation_date + timedelta(days=round(req.horizon_months * DAYS_PER_MONTH))
        hor_res, _, _ = self._compute(prep, horizon)
        cfg = self.config.engine
        notes = [
            "Lognormal paths around the model value at the horizon. Dispersion grows with months "
            "since the last round. Sigma by stage is a placeholder in config/model.yaml.",
            "Paths ignore new rounds, shutdowns and acquisitions that have not happened yet.",
        ]
        if hor_res.override:
            samples = [hor_res.value] * req.n_paths
        else:
            stage = basis.stage if basis else None
            sigma = cfg.sigma_by_stage.get(stage or "", cfg.sigma_default)
            sd = sigma * math.sqrt(max(hor_res.months_since_round, cfg.min_months) / 12.0)
            rng = random.Random(req.seed)
            samples = sorted(
                hor_res.value * math.exp(sd * rng.gauss(0, 1)) for _ in range(req.n_paths)
            )
        samples = sorted(samples)
        notes += _basis_notes(basis, hor_res.override)
        pct = {
            f"p{int(q * 100):02d}": _percentile(samples, q) for q in (0.05, 0.25, 0.5, 0.75, 0.95)
        }
        return SimulationOut(
            company_id=req.company_id,
            company_name=prep.company_name,
            as_of=self.clock(),
            valuation_date=prep.valuation_date,
            horizon_date=horizon,
            horizon_months=req.horizon_months,
            n_paths=req.n_paths,
            seed=req.seed,
            current_value=now_res.value,
            percentiles=pct,
            mean=sum(samples) / len(samples),
            range=Range(low=_percentile(samples, 0.10), high=_percentile(samples, 0.90)),
            grade=hor_res.grade,
            model_version=hor_res.model_version,
            evidence=evidence,
            notes=notes,
        )


@contextmanager
def open_service(
    db_path: Path | str,
    config: Config,
    signal: Signal | None = None,
    clock: Callable[[], datetime] | None = None,
) -> Iterator[MarkService]:
    """Open a connection for one unit of work and close it afterwards."""
    conn = storage.connect(db_path)
    try:
        if clock is None:
            yield MarkService(conn, config, signal)
        else:
            yield MarkService(conn, config, signal, clock)
    finally:
        conn.close()
