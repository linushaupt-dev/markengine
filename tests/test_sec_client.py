from pathlib import Path

import httpx
import pytest

from markengine.sec_client import (
    MissingUserAgentError,
    SecClient,
    SecFetchError,
    user_agent_from_env,
)

URL = "https://www.sec.gov/Archives/edgar/x"


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def make_client(tmp_path: Path, handler, ft: FakeTime | None = None, **kw) -> SecClient:
    ft = ft or FakeTime()
    return SecClient(
        tmp_path,
        user_agent="Test Agent test@example.com",
        transport=httpx.MockTransport(handler),
        sleep=ft.sleep,
        clock=ft.clock,
        **kw,
    )


def test_user_agent_required() -> None:
    with pytest.raises(MissingUserAgentError):
        user_agent_from_env({})
    assert user_agent_from_env({"SEC_USER_AGENT": " A b@c.d "}) == "A b@c.d"


def test_declared_user_agent_is_sent(tmp_path: Path) -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.headers["user-agent"])
        return httpx.Response(200, text="ok")

    make_client(tmp_path, handler).get_text(URL)
    assert seen == ["Test Agent test@example.com"]


def test_cache_means_no_url_fetched_twice(tmp_path: Path) -> None:
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, text="body")

    client = make_client(tmp_path, handler)
    assert client.get_text(URL) == "body"
    assert client.get_text(URL) == "body"
    # a fresh client over the same cache dir also hits the disk, not the network
    assert make_client(tmp_path, handler).get_text(URL) == "body"
    assert calls == 1


def test_rate_limit_at_most_five_per_second(tmp_path: Path) -> None:
    ft = FakeTime()
    stamps: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        stamps.append(ft.now)
        return httpx.Response(200, text="x")

    client = make_client(tmp_path, handler, ft)
    for i in range(11):
        client.get_text(f"{URL}/{i}")
    window = [s for s in stamps if s < stamps[0] + 1.0]
    assert len(window) <= 5
    assert stamps[-1] - stamps[0] >= 10 * 0.2 - 1e-9


def test_cannot_configure_above_five_rps(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        make_client(tmp_path, lambda r: httpx.Response(200), max_rps=10)


@pytest.mark.parametrize("status", [429, 403])
def test_exponential_backoff_then_success(tmp_path: Path, status: int) -> None:
    ft = FakeTime()
    codes = iter([status, status, status, 200])

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(next(codes), text="done")

    client = make_client(tmp_path, handler, ft)
    assert client.get_text(URL) == "done"
    backoffs = [s for s in ft.sleeps if s >= 1.0]
    assert backoffs == [1.0, 2.0, 4.0]


def test_gives_up_and_does_not_cache_errors(tmp_path: Path) -> None:
    client = make_client(tmp_path, lambda r: httpx.Response(429), max_retries=2, base_backoff=0.01)
    with pytest.raises(SecFetchError):
        client.get_text(URL)
    assert list(tmp_path.iterdir()) == []


def test_404_raises(tmp_path: Path) -> None:
    client = make_client(tmp_path, lambda r: httpx.Response(404))
    with pytest.raises(SecFetchError):
        client.get_text(URL)
