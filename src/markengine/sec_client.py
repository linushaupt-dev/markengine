"""SEC fair access client: declared User Agent, rate limit, backoff, disk cache."""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path

import httpx

MAX_REQUESTS_PER_SECOND = 5.0
RETRY_STATUSES = frozenset({429, 403})


class MissingUserAgentError(RuntimeError):
    pass


class SecFetchError(RuntimeError):
    pass


def user_agent_from_env(env: Mapping[str, str] | None = None) -> str:
    source = os.environ if env is None else env
    ua = source.get("SEC_USER_AGENT", "").strip()
    if not ua:
        raise MissingUserAgentError(
            "Set SEC_USER_AGENT to a declared contact, e.g. 'Name name@example.com'."
        )
    return ua


class SecClient:
    def __init__(
        self,
        cache_dir: Path,
        user_agent: str | None = None,
        transport: httpx.BaseTransport | None = None,
        max_rps: float = MAX_REQUESTS_PER_SECOND,
        max_retries: int = 5,
        base_backoff: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_rps > MAX_REQUESTS_PER_SECOND:
            raise ValueError("SEC fair access allows at most 5 requests per second")
        self.user_agent = user_agent or user_agent_from_env()
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._min_interval = 1.0 / max_rps
        self._max_retries = max_retries
        self._base_backoff = base_backoff
        self._sleep = sleep
        self._clock = clock
        self._last_request = float("-inf")
        self.network_calls = 0
        headers = {"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate"}
        self._http = httpx.Client(
            headers=headers,
            transport=transport,
            timeout=30.0,
            follow_redirects=True,
        )

    def _cache_path(self, url: str) -> Path:
        return self.cache_dir / hashlib.sha256(url.encode()).hexdigest()

    def _throttle(self) -> None:
        wait = self._min_interval - (self._clock() - self._last_request)
        if wait > 0:
            self._sleep(wait)
        self._last_request = self._clock()

    def get_bytes(self, url: str) -> bytes:
        path = self._cache_path(url)
        if path.exists():
            return path.read_bytes()
        for attempt in range(self._max_retries + 1):
            self._throttle()
            self.network_calls += 1
            resp = self._http.get(url)
            if resp.status_code in RETRY_STATUSES:
                self._sleep(self._base_backoff * (2**attempt))
                continue
            if resp.status_code == 404:
                raise SecFetchError(f"404 for {url}")
            resp.raise_for_status()
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(resp.content)
            tmp.replace(path)
            return resp.content
        raise SecFetchError(f"gave up after {self._max_retries} retries: {url}")

    def get_text(self, url: str) -> str:
        return self.get_bytes(url).decode("utf-8", errors="replace")

    def close(self) -> None:
        self._http.close()
