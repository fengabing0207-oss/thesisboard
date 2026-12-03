import multiprocessing
import time

import pytest

from src.market_news import NewsFetchError
from src.news_collector import collect_ticker_news
from src.news_store import list_news_items
from src.provider_deadline import bounded_fetch


def slow_provider(symbol):
    time.sleep(10)
    return [{"title": "too late"}]


def test_real_worker_is_terminated_on_deadline():
    before = {p.pid for p in multiprocessing.active_children()}
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        bounded_fetch("TEST", timeout=0.1, fetcher=slow_provider)
    assert time.monotonic() - started < 3
    assert {p.pid for p in multiprocessing.active_children()} == before


def test_provider_recovers_without_replacing_first_seen(tmp_path):
    calls = []
    def fetcher(symbol):
        calls.append(symbol)
        if len(calls) == 1:
            raise NewsFetchError("temporary")
        return [{"title": "Synthetic headline", "providerPublishTime": 1}]
    path = tmp_path / "news.db"
    first = collect_ticker_news(["TEST"], fetcher=fetcher, sleeper=lambda _: None, db_path=path,
                               observed_at="2026-12-03T15:00:00Z")
    assert first["per_ticker"]["TEST"]["attempts"] == 2
    second = collect_ticker_news(["TEST"], fetcher=fetcher, db_path=path, observed_at="2026-12-04T15:00:00Z")
    assert second["existing_versions"] == 1
    assert list_news_items(path)[0]["first_seen_at"] == "2026-12-03T15:00:00+00:00"
