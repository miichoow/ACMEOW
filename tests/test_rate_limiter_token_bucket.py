"""SmartRateLimiter enforces its configured rate and burst as a token bucket."""

from __future__ import annotations

import threading
import types

import pytest

import acmeow._internal.rate_limiter as rl
from acmeow import RateLimitConfig, SmartRateLimiter


class _Clock:
    """Fake monotonic clock: sleeping advances it instantly."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(rl, "time", types.SimpleNamespace(monotonic=fake.monotonic, sleep=fake.sleep))
    return fake


def test_rate_below_one_per_second_is_honoured(clock: _Clock) -> None:
    limiter = SmartRateLimiter(RateLimitConfig(requests_per_second=0.2, burst_size=1, max_wait=60))
    start = clock.now

    for _ in range(4):
        assert limiter.acquire() is True

    # One request every 5 seconds: the 4th comes 15 seconds after the 1st.
    assert clock.now - start >= 15.0 - 1e-6


def test_burst_refills_after_an_idle_period(clock: _Clock) -> None:
    limiter = SmartRateLimiter(RateLimitConfig(requests_per_second=1, burst_size=5))

    assert all(limiter.acquire(timeout=0) for _ in range(5))
    assert limiter.acquire(timeout=0) is False

    clock.sleep(10)

    assert all(limiter.acquire(timeout=0) for _ in range(5))
    assert limiter.acquire(timeout=0) is False


def test_burst_refills_at_the_configured_rate(clock: _Clock) -> None:
    limiter = SmartRateLimiter(RateLimitConfig(requests_per_second=2, burst_size=4))
    assert all(limiter.acquire(timeout=0) for _ in range(4))

    clock.sleep(1)  # 2 requests per second: two tokens back

    assert limiter.acquire(timeout=0) is True
    assert limiter.acquire(timeout=0) is True
    assert limiter.acquire(timeout=0) is False


def test_concurrent_callers_never_exceed_the_burst() -> None:
    limiter = SmartRateLimiter(RateLimitConfig(requests_per_second=0.001, burst_size=5))
    barrier = threading.Barrier(50)
    granted: list[bool] = []
    lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        result = limiter.acquire(timeout=0)
        with lock:
            granted.append(result)

    threads = [threading.Thread(target=worker) for _ in range(50)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert granted.count(True) == 5
