"""Candidate linking. Rows are constructed inline for the test and are not data."""

from pathlib import Path

from markengine import entities, linking, storage


def cand(name: str, cik: str, first: str, labeled: str = "safe") -> dict[str, str]:
    return {
        "company_name": name,
        "cik": cik,
        "first_filing_date": first,
        "labeled_instrument": labeled,
    }


def test_two_offerings_of_one_cik_are_one_company_with_two_rounds() -> None:
    conn = storage.connect(":memory:")
    report = linking.link_candidates(
        conn,
        [
            cand("Alpha Labs Inc", "0000000001", "2024-01-01"),
            cand("Alpha Labs Inc", "0000000001", "2025-06-01", "priced"),
            cand("Beta Works LLC", "0000000002", "2025-01-01"),
        ],
    )
    assert report.companies == 2
    assert report.created == 2
    assert [c.company_name for c in report.two_plus_formc] == ["Alpha Labs Inc"]
    assert report.two_plus_formc_eligible[0].formc_eligible == 2


def test_ineligible_instruments_do_not_count_as_eligible() -> None:
    conn = storage.connect(":memory:")
    report = linking.link_candidates(
        conn,
        [
            cand("Gamma Debt Co", "0000000003", "2024-01-01", ""),
            cand("Gamma Debt Co", "0000000003", "2025-01-01", ""),
        ],
    )
    assert len(report.two_plus_formc) == 1
    assert report.two_plus_formc_eligible == []


def test_existing_form_d_company_is_matched_by_cik_and_form_d_rounds_count() -> None:
    conn = storage.connect(":memory:")
    cid = entities.get_or_create_company(conn, "0000000004", "Delta Robotics Inc")
    conn.execute(
        "INSERT INTO rounds (root_accession, company_id, latest_accession, round_date, "
        "n_filings, chain_complete, amount_sold, is_operating_candidate) "
        "VALUES ('x-1', ?, 'x-1', '2024-05-01', 1, 1, '500000', 1)",
        (cid,),
    )
    conn.execute(
        "INSERT INTO rounds (root_accession, company_id, latest_accession, round_date, "
        "n_filings, chain_complete, amount_sold, is_operating_candidate) "
        "VALUES ('x-2', ?, 'x-2', '2024-06-01', 1, 1, '0', 1)",
        (cid,),
    )  # zero sold is not a usable round
    rows = [cand("Delta Robotics, Inc.", "0000000004", "2025-01-01")]
    report = linking.link_candidates(conn, rows)
    assert report.created == 0
    assert report.matched_existing == 1
    link = report.links[0]
    assert (link.n_formc, link.formd_rounds, link.n_total) == (1, 1, 2)
    assert len(report.two_plus_total) == 1
    assert report.two_plus_formc == []


def test_unique_normalized_name_links_across_ciks_but_is_flagged_for_review() -> None:
    conn = storage.connect(":memory:")
    cid = entities.get_or_create_company(conn, "0000000005", "Epsilon Bio Inc")
    report = linking.link_candidates(
        conn, [cand("Epsilon Bio, Inc.", "0000000099", "2025-01-01")]
    )
    assert report.links[0].company_id == cid
    assert report.links[0].needs_review
    assert report.low_confidence_links == 1
    assert report.created == 0


def test_ambiguous_name_never_merges() -> None:
    conn = storage.connect(":memory:")
    a = entities.get_or_create_company(conn, "0000000006", "Zeta Co LLC")
    b = entities.get_or_create_company(conn, "0000000007", "Zeta Inc")
    report = linking.link_candidates(conn, [cand("Zeta Corp", "0000000008", "2025-01-01")])
    assert report.links[0].company_id not in (a, b)
    assert report.created == 1


def test_links_file_is_written(tmp_path: Path) -> None:
    conn = storage.connect(":memory:")
    report = linking.link_candidates(conn, [cand("Eta Inc", "0000000009", "2025-01-01")])
    out = tmp_path / "out" / "links.csv"
    linking.write_links(out, report)
    header = out.read_text().splitlines()[0]
    assert header.split(",") == list(linking.LINK_COLUMNS)
