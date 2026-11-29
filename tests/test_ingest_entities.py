from datetime import date
from pathlib import Path

from markengine import entities, ingest, storage
from markengine.sec_client import SecClient
from tests.conftest import fixture_transport


def make(tmp_path: Path):
    client = SecClient(
        tmp_path / "cache",
        user_agent="Test test@example.com",
        transport=fixture_transport(),
        sleep=lambda s: None,
    )
    return storage.connect(":memory:"), client


def test_ingest_end_to_end(tmp_path: Path) -> None:
    conn, client = make(tmp_path)
    stats = ingest.ingest_formd(conn, client, date(2026, 11, 6), date(2026, 11, 6))
    assert stats.listed == 7
    assert stats.fetched == 7
    assert stats.chain_fetched == 1  # predecessor of the amendment, outside the window
    assert stats.errors == []
    assert conn.execute("SELECT COUNT(*) FROM filings").fetchone()[0] == 8

    # rerun is idempotent and fetches nothing new
    calls = client.network_calls
    again = ingest.ingest_formd(conn, client, date(2026, 11, 6), date(2026, 11, 6))
    assert again.fetched == 0 and again.skipped_existing == 7
    assert client.network_calls == calls


def test_amendment_chain_is_one_round_latest_wins(tmp_path: Path) -> None:
    conn, client = make(tmp_path)
    ingest.ingest_formd(conn, client, date(2026, 11, 6), date(2026, 11, 6))
    cari = conn.execute(
        "SELECT * FROM rounds WHERE root_accession = '0001930994-25-000002'"
    ).fetchone()
    assert cari["n_filings"] == 2
    assert cari["latest_accession"] == "0001930994-26-000001"
    assert cari["chain_complete"] == 1
    assert cari["amount_sold"] == "280000"
    assert cari["round_date"] == "2025-07-09"


def test_two_new_filings_same_issuer_are_two_rounds(tmp_path: Path) -> None:
    conn, client = make(tmp_path)
    ingest.ingest_formd(conn, client, date(2026, 11, 6), date(2026, 11, 6))
    rows = conn.execute(
        "SELECT round_date, filing_lag_days FROM rounds r JOIN companies c ON c.id = r.company_id "
        "WHERE c.cik = '0002163963' ORDER BY round_date"
    ).fetchall()
    assert [r["round_date"] for r in rows] == ["2026-03-19", "2026-10-14"]
    assert rows[0]["filing_lag_days"] == 232


def test_operating_split_for_fixture_day(tmp_path: Path) -> None:
    conn, client = make(tmp_path)
    ingest.ingest_formd(conn, client, date(2026, 11, 6), date(2026, 11, 6))
    split = ingest.operating_split(conn, date(2026, 11, 6))
    assert split == {"operating_candidates": 6, "non_operating": 1, "total": 7}


def test_no_individuals_or_street_addresses_in_database(tmp_path: Path) -> None:
    conn, client = make(tmp_path)
    ingest.ingest_formd(conn, client, date(2026, 11, 6), date(2026, 11, 6))
    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    columns = {t: [c[1] for c in conn.execute(f"PRAGMA table_info({t})")] for t in tables}
    flat = " ".join(c for cols in columns.values() for c in cols).lower()
    for banned in ("street", "person", "phone", "signer", "address", "related"):
        assert banned not in flat


def test_missing_user_agent_cli_exits(monkeypatch, tmp_path: Path) -> None:
    from markengine import cli

    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    code = cli.main(
        ["--db", str(tmp_path / "x.db"), "ingest", "formd", "--since", "2026-11-06",
         "--cache-dir", str(tmp_path / "c")]
    )  # fmt: skip
    assert code == 2


def test_normalize_name_strips_suffix_and_punctuation() -> None:
    assert entities.normalize_name("Acme, Inc.") == "acme"
    assert entities.normalize_name("The Acme Corporation") == "acme"
    assert entities.normalize_name("Foo & Bar LLC") == "foo and bar"


def test_resolve_cik_alias_normalized_fuzzy_none() -> None:
    conn = storage.connect(":memory:")
    acme = entities.get_or_create_company(conn, "123", "Acme Robotics, Inc.", ["Acme Bots"])
    entities.get_or_create_company(conn, "456", "Zephyr Labs LLC")

    m = entities.resolve(conn, "whatever", cik="0000000123")
    assert (m.company_id, m.method, m.confidence) == (acme, "cik", 1.0)

    m = entities.resolve(conn, "ACME BOTS Corp")
    assert (m.company_id, m.method) == (acme, "alias")

    m = entities.resolve(conn, "Acme Robotics")
    assert (m.company_id, m.method, m.confidence) == (acme, "normalized", 0.90)

    m = entities.resolve(conn, "Acme Roboticss")
    assert m.company_id == acme and m.method == "fuzzy" and m.confidence < 0.90

    m = entities.resolve(conn, "Totally Different")
    assert (m.company_id, m.method, m.confidence) == (None, "none", 0.0)


def test_manual_alias_and_ambiguity() -> None:
    conn = storage.connect(":memory:")
    a = entities.get_or_create_company(conn, "1", "Alpha Co")
    entities.get_or_create_company(conn, "2", "Alpha Inc")  # same normalized name
    assert entities.resolve(conn, "Alpha").company_id is None  # ambiguous: never guess
    entities.add_alias(conn, a, "Alpha Rocket")
    assert entities.resolve(conn, "alpha rocket").company_id == a
