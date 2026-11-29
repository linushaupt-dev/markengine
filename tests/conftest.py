from pathlib import Path

import httpx
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


def read_fixture(accession: str) -> str:
    return (FIXTURES / f"{accession}.xml").read_text(encoding="utf-8")


def fixture_transport() -> httpx.MockTransport:
    """Serve the daily index and primary docs from fixtures, 404 for anything else."""
    index_text = (FIXTURES / "form.20261106.idx").read_text(encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("form.20261106.idx"):
            return httpx.Response(200, text=index_text)
        if url.endswith("primary_doc.xml"):
            nodash = url.split("/")[-2]
            acc = f"{nodash[:10]}-{nodash[10:12]}-{nodash[12:]}"
            path = FIXTURES / f"{acc}.xml"
            if path.exists():
                return httpx.Response(200, text=path.read_text(encoding="utf-8"))
        return httpx.Response(404)

    return httpx.MockTransport(handler)
