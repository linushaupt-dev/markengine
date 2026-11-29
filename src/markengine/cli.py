"""markengine command line."""

from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import date
from pathlib import Path

from markengine import (
    archive,
    backtest,
    formc,
    ingest,
    labeled,
    ladder,
    linking,
    storage,
    universe,
)
from markengine.config import load_config
from markengine.sec_client import MissingUserAgentError, SecClient

DEFAULT_DB = Path("data/markengine.db")
DEFAULT_CACHE = Path(".cache/sec")
DEFAULT_TEMPLATE = Path("templates/labeled_rounds.csv")
DEFAULT_FORMC_REVIEW = Path("data/review/formc_candidates.csv")
DEFAULT_FORMC_LINKS = Path("data/review/formc_company_links.csv")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="markengine")
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--config", type=Path, default=None)
    sub = p.add_subparsers(dest="command", required=True)

    ing = sub.add_parser("ingest", help="ingest source data")
    ing_sub = ing.add_subparsers(dest="source", required=True)
    fd = ing_sub.add_parser("formd", help="ingest Form D filings")
    fd.add_argument("--since", type=date.fromisoformat, required=True)
    fd.add_argument("--until", type=date.fromisoformat, default=None)
    fd.add_argument("--cik", default=None, help="use data.sec.gov submissions for one CIK")
    fd.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    fd.add_argument("--no-chains", action="store_true")

    rep = sub.add_parser("report", help="reports")
    rep_sub = rep.add_subparsers(dest="report", required=True)
    split = rep_sub.add_parser("formd-split", help="operating candidates vs funds for one day")
    split.add_argument("--date", type=date.fromisoformat, required=True)

    week = rep_sub.add_parser("formd-week", help="Form D universe counts for a filing date window")
    week.add_argument("--since", type=date.fromisoformat, required=True)
    week.add_argument("--until", type=date.fromisoformat, required=True)
    week.add_argument("--formc-file", type=Path, default=DEFAULT_FORMC_REVIEW)
    week.add_argument("--out", type=Path, default=None)

    lab = sub.add_parser("labeled", help="labeled rounds")
    lab_sub = lab.add_subparsers(dest="action", required=True)
    tpl = lab_sub.add_parser("template", help="write an empty labeled_rounds.csv template")
    tpl.add_argument("--out", type=Path, default=DEFAULT_TEMPLATE)
    load = lab_sub.add_parser("load", help="validate and load a labeled_rounds.csv")
    load.add_argument("path", type=Path)
    val = lab_sub.add_parser(
        "validate", help="check hand entered rows and print one clear error per bad row"
    )
    val.add_argument("path", type=Path)
    lk = lab_sub.add_parser(
        "link-candidates", help="group Form C candidates by company and count multi round ones"
    )
    lk.add_argument("--file", type=Path, default=DEFAULT_FORMC_REVIEW)
    lk.add_argument("--out", type=Path, default=DEFAULT_FORMC_LINKS)
    xc = lab_sub.add_parser(
        "extract-formc", help="find Form C offerings and write a review file, never labeled data"
    )
    xc.add_argument("--since", type=date.fromisoformat, required=True)
    xc.add_argument("--until", type=date.fromisoformat, default=None)
    xc.add_argument("--out", type=Path, default=DEFAULT_FORMC_REVIEW)
    xc.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    xc.add_argument(
        "--window-only",
        action="store_true",
        help="skip earlier offerings of the issuers found in the window",
    )

    bt = sub.add_parser("backtest", help="run a backtest on labeled rounds")
    bt.add_argument("--model", default="baseline")
    bt.add_argument("--test-start", type=date.fromisoformat, default=None)
    bt.add_argument("--no-save", action="store_true")
    bt.add_argument("--report-out", type=Path, default=Path("reports/backtest_latest.md"))

    marks = sub.add_parser("marks", help="archived marks")
    marks_sub = marks.add_subparsers(dest="action", required=True)
    marks_sub.add_parser("score", help="score old marks against rounds that arrived since")

    ev = sub.add_parser("event", help="record a shutdown or acquisition")
    ev_sub = ev.add_subparsers(dest="action", required=True)
    add = ev_sub.add_parser("add", help="add a sourced company event")
    add.add_argument("--company-id", type=int, required=True)
    add.add_argument("--kind", choices=["shutdown", "acquisition"], required=True)
    add.add_argument("--date", type=date.fromisoformat, required=True)
    add.add_argument("--price", type=float, default=None, help="required for an acquisition")
    add.add_argument("--source-url", required=True)

    serve = sub.add_parser("serve", help="run the REST API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("mcp", help="run the MCP server over stdio")
    return p


def _cmd_marks_score(conn) -> int:
    s = archive.score_marks(conn)
    print(
        f"newly scored={s.newly_scored} waiting for a new round={s.waiting_for_new_round} "
        f"skipped (shutdown or acquisition)={s.skipped_overridden}"
    )
    rep = archive.score_report(conn)
    if rep["n"]:
        print(
            f"all scored marks: n={rep['n']} "
            f"median abs log error={rep['median_abs_log_error']:.3f} "
            f"range coverage={rep['coverage']:.0%}"
        )
    return 0


def _cmd_event_add(args: argparse.Namespace, conn) -> int:
    try:
        event_id = archive.add_event(
            conn, args.company_id, args.kind, args.date, args.source_url, args.price
        )
    except (ValueError, sqlite3.DatabaseError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"recorded event {event_id}")
    return 0


def _cmd_extract_formc(args: argparse.Namespace) -> int:
    until = args.until or date.today()
    try:
        client = SecClient(args.cache_dir)
    except MissingUserAgentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        rows, stats = formc.extract_candidates(
            client, args.since, until, include_history=not args.window_only
        )
    finally:
        client.close()
    total = formc.write_candidates(args.out, rows)
    print(
        f"issuers with Form C activity={stats.issuers} offerings={stats.offerings} "
        f"withdrawn (excluded)={stats.withdrawn_excluded} candidates this run={stats.candidates} "
        f"rows in {args.out}={total} errors={len(stats.errors)}"
    )
    print("Review file only. Nothing was written to labeled_rounds.csv or the database.")
    for err in stats.errors[:20]:
        print(f"  {err}", file=sys.stderr)
    return 0


def _cmd_ingest(args: argparse.Namespace, conn) -> int:
    until = args.until or date.today()
    try:
        client = SecClient(args.cache_dir)
    except MissingUserAgentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        stats = ingest.ingest_formd(
            conn, client, args.since, until, args.cik, follow_chains=not args.no_chains
        )
    finally:
        client.close()
    print(
        f"listed={stats.listed} fetched={stats.fetched} existing={stats.skipped_existing} "
        f"chain_fetched={stats.chain_fetched} rounds={stats.rounds} errors={len(stats.errors)}"
    )
    for err in stats.errors[:20]:
        print(f"  {err}", file=sys.stderr)
    return 0


def _cmd_engine_backtest(args: argparse.Namespace, conn, config, rounds) -> int:
    """Run the lever ladder on a time split and write reports/backtest_latest.md."""
    res = ladder.run_ladder(rounds, config, args.test_start)
    n_companies = len({r.company_id for r in rounds})
    note = (
        f"{len(rounds)} labeled rounds from {n_companies} companies, loaded from a user supplied "
        "labeled_rounds.csv. The loader refuses synthetic rows, so none feed this report."
        if rounds
        else "The labeled_rounds table is empty. No real labeled data has been supplied yet."
    )
    text = ladder.render_report(res, config, note)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(text, encoding="utf-8")
    print(f"verdict: {res.verdict} ({res.verdict_reason})")
    if res.baseline is not None:
        print(text.split("## Levers, one at a time", 1)[-1].split("## By stage", 1)[0])
        if res.final is not None and not args.no_save:
            backtest.save_backtest(conn, res.baseline)
            backtest.save_backtest(conn, res.final)
    print(f"wrote {args.report_out}")
    return 0


def _cmd_backtest(args: argparse.Namespace, conn) -> int:
    from markengine.models import make_model

    config = load_config(args.config)
    rounds = backtest.load_rounds(conn)
    if args.model == "engine":
        return _cmd_engine_backtest(args, conn, config, rounds)
    try:
        model = make_model(args.model, config)
    except KeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    result = backtest.run_backtest(rounds, model, args.test_start)
    if result.overall.n == 0:
        print(
            "No predictions possible: the labeled_rounds table needs companies with two or "
            "more labeled rounds. See templates/labeled_rounds.csv and `markengine labeled load`."
        )
        return 0
    print(backtest.format_result(result))
    if not args.no_save:
        backtest.save_backtest(conn, result)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "labeled" and args.action == "template":
        labeled.write_template(args.out)
        print(f"wrote {args.out}")
        return 0
    if args.command == "labeled" and args.action == "extract-formc":
        return _cmd_extract_formc(args)
    conn = storage.connect(args.db)
    if args.command == "ingest" and args.source == "formd":
        return _cmd_ingest(args, conn)
    if args.command == "report" and args.report == "formd-split":
        split = ingest.operating_split(conn, args.date)
        print(f"Form D filings indexed {args.date}: {split}")
        return 0
    if args.command == "labeled" and args.action == "link-candidates":
        if not args.file.exists():
            print(f"error: {args.file} not found, run extract-formc first", file=sys.stderr)
            return 2
        link_report = linking.link_candidates(conn, formc.read_candidates(args.file))
        linking.write_links(args.out, link_report)
        print(link_report.render())
        print(f"wrote {args.out}")
        return 0
    if args.command == "report" and args.report == "formd-week":
        formc_ciks = (
            {r["cik"] for r in formc.read_candidates(args.formc_file)}
            if args.formc_file.exists()
            else set()
        )
        text = universe.build_report(
            conn, load_config(args.config), args.since, args.until, formc_ciks
        ).render()
        print(text)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8")
            print(f"wrote {args.out}")
        return 0
    if args.command == "labeled" and args.action == "validate":
        if not args.path.exists():
            print(f"error: {args.path} not found", file=sys.stderr)
            return 2
        _, check = labeled.validate_csv(conn, args.path, load_config(args.config))
        print(check.render("rows valid"))
        print("Nothing was loaded. Use `labeled load` once this reports no rejected rows.")
        return 1 if check.rejected else 0
    if args.command == "labeled" and args.action == "load":
        report = labeled.load_labeled_csv(conn, args.path, load_config(args.config))
        print(report.render())
        return 1 if report.rejected else 0
    if args.command == "backtest":
        return _cmd_backtest(args, conn)
    if args.command == "marks" and args.action == "score":
        return _cmd_marks_score(conn)
    if args.command == "event" and args.action == "add":
        return _cmd_event_add(args, conn)
    if args.command == "serve":
        import uvicorn

        from markengine.api import create_app

        uvicorn.run(create_app(args.db, args.config), host=args.host, port=args.port)
        return 0
    if args.command == "mcp":
        from markengine.mcp_server import create_server

        create_server(args.db, args.config).run("stdio")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
