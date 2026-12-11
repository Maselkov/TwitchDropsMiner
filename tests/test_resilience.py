from __future__ import annotations

import asyncio
from types import SimpleNamespace

import aiohttp
import pytest

import webui.resilience as resilience
from webui.resilience import MaintenanceFallback, make_deadline_backoff
from webui.watchdog import Watchdog


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def make_client(state_name: str = "CHANNEL_SWITCH"):
    from constants import State

    logged_in = asyncio.Event()
    logged_in.set()
    client = SimpleNamespace(
        _auth_state=SimpleNamespace(_logged_in=logged_in),
        _state=State[state_name],
        printed=[],
    )

    def change_state(state):
        if client._state is not State.EXIT:
            client._state = state

    client.change_state = change_state
    client.print = client.printed.append
    return client


def test_deadline_backoff_requests_reload():
    from utils import ExponentialBackoff
    from constants import State
    from exceptions import ReloadRequest

    clock = Clock()
    client = make_client()
    Backoff = make_deadline_backoff(ExponentialBackoff, lambda: client, 600, clock=clock)
    backoff = Backoff(maximum=180)
    next(backoff)
    clock.t = 599
    next(backoff)
    clock.t = 601
    with pytest.raises(ReloadRequest):
        next(backoff)
    assert client._state is State.RESTART


def test_deadline_backoff_does_not_override_exit():
    from utils import ExponentialBackoff
    from constants import State
    from exceptions import ReloadRequest

    clock = Clock()
    client = make_client("EXIT")
    Backoff = make_deadline_backoff(ExponentialBackoff, lambda: client, 10, clock=clock)
    backoff = Backoff()
    clock.t = 11
    with pytest.raises(ReloadRequest):
        next(backoff)
    assert client._state is State.EXIT


def test_real_request_loop_is_bounded(monkeypatch):
    """Twitch.request against a dead network now ends in a ReloadRequest."""
    import twitch
    from utils import ExponentialBackoff
    from exceptions import ReloadRequest

    clock = Clock()
    client = make_client()

    class DeadSession:
        timeout = aiohttp.ClientTimeout(total=10)

        def request(self, *args, **kwargs):
            async def fail():
                clock.t += 60
                raise aiohttp.ClientConnectionError("network down")
            return fail()

    async def get_session():
        return DeadSession()

    async def coro_unless_closed(coro):
        return await coro

    async def never_closed():
        await asyncio.sleep(3600)

    fake_self = SimpleNamespace(
        get_session=get_session,
        settings=SimpleNamespace(proxy=None),
        gui=SimpleNamespace(
            close_requested=False,
            coro_unless_closed=coro_unless_closed,
            wait_until_closed=never_closed,
        ),
        print=lambda *a, **k: None,
    )
    monkeypatch.setattr(
        twitch,
        "ExponentialBackoff",
        make_deadline_backoff(ExponentialBackoff, lambda: client, 300, clock=clock),
    )
    # no real sleeping between retries
    real_wait_for = asyncio.wait_for

    async def fast_wait_for(aw, timeout):
        return await real_wait_for(aw, timeout=0)

    monkeypatch.setattr(twitch.asyncio, "wait_for", fast_wait_for)

    async def scenario():
        async with twitch.Twitch.request(fake_self, "GET", "https://example.invalid"):
            pass

    with pytest.raises(ReloadRequest):
        asyncio.run(scenario())


def test_websocket_pool_start_times_out(monkeypatch):
    from constants import State
    from exceptions import ReloadRequest

    monkeypatch.setattr(resilience, "WS_START_TIMEOUT", 0.05)
    client = make_client()

    class Pool:
        def __init__(self):
            self._twitch = client

        async def start(self):
            await asyncio.Event().wait()

    Pool.start = resilience.wrap_pool_start(Pool.start)

    with pytest.raises(ReloadRequest):
        asyncio.run(Pool().start())
    assert client._state is State.RESTART


def test_websocket_pool_start_passes_through(monkeypatch):
    monkeypatch.setattr(resilience, "WS_START_TIMEOUT", 1)

    class Pool:
        _twitch = None

        async def start(self):
            return "ok"

    Pool.start = resilience.wrap_pool_start(Pool.start)
    assert asyncio.run(Pool().start()) == "ok"


def test_maintenance_fallback_triggers_inventory_fetch():
    from constants import State

    clock = Clock()
    wd = Watchdog(clock=clock)
    fb = MaintenanceFallback(wd, 4200, clock=clock)
    client = make_client()
    fb.inventory_fetched()
    wd.main_busy_since = None  # main loop parked
    clock.t = 4000
    assert not fb.check(client)
    clock.t = 4300
    assert fb.check(client)
    assert client._state is State.INVENTORY_FETCH
    # not again right away
    client._state = State.CHANNEL_SWITCH
    clock.t = 4400
    assert not fb.check(client)


def test_maintenance_fallback_leaves_busy_loop_alone():
    clock = Clock()
    wd = Watchdog(clock=clock)
    fb = MaintenanceFallback(wd, 100, clock=clock)
    client = make_client()
    fb.inventory_fetched()
    wd.main_busy_since = 0.0
    clock.t = 10_000
    assert not fb.check(client)
