from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from webui.watchdog import Watchdog, _TrackedEvent


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class FakeWatching:
    def __init__(self) -> None:
        self.value = None

    def has_value(self) -> bool:
        return self.value is not None

    def get_with_default(self, default):
        return self.value if self.value is not None else default


def make_client(logged_in: bool = True):
    ev = asyncio.Event()
    if logged_in:
        ev.set()
    return SimpleNamespace(
        _auth_state=SimpleNamespace(_logged_in=ev),
        _state=SimpleNamespace(name="INVENTORY_FETCH"),
        watching_channel=FakeWatching(),
        _watching_task=None,
    )


@pytest.fixture
def wd(monkeypatch):
    for var in (
        "WATCHDOG_MAIN_TIMEOUT", "WATCHDOG_IDLE_TIMEOUT", "WATCHDOG_WATCH_TIMEOUT",
        "WATCHDOG_EXIT_ON_STALL",
    ):
        monkeypatch.delenv(var, raising=False)
    clock = Clock()
    w = Watchdog(clock=clock)
    w.clock = clock  # type: ignore[attr-defined]
    return w


def test_logged_out_is_never_stalled(wd):
    client = make_client(logged_in=False)
    wd.main_busy_since = wd.clock.t
    wd.clock.t += 100_000
    assert wd.evaluate(client) is None


def test_main_loop_busy_too_long(wd):
    client = make_client()
    wd.evaluate(client)  # records login time
    wd.main_woken()
    wd.clock.t += wd.main_timeout - 1
    assert wd.evaluate(client) is None
    wd.clock.t += 2
    reason = wd.evaluate(client)
    assert reason is not None and "INVENTORY_FETCH" in reason


def test_busy_time_before_login_does_not_count(wd):
    client = make_client(logged_in=False)
    wd.main_started()  # _run starts, then blocks waiting for the user to log in
    wd.clock.t += 10 * wd.main_timeout
    assert wd.evaluate(client) is None
    client._auth_state._logged_in.set()
    assert wd.evaluate(client) is None
    wd.clock.t += 5
    assert wd.evaluate(client) is None


def test_waiting_main_loop_is_healthy_until_idle_timeout(wd):
    client = make_client()
    wd.evaluate(client)
    wd.main_woken()
    wd.main_waiting()
    wd.clock.t += wd.idle_timeout - 1
    assert wd.evaluate(client) is None
    wd.clock.t += 2
    assert "not woken" in wd.evaluate(client)
    # a maintenance wake-up clears it
    wd.main_woken()
    wd.main_waiting()
    assert wd.evaluate(client) is None


def test_watch_loop_stall(wd):
    client = make_client()
    wd.evaluate(client)
    wd.main_woken()
    wd.main_waiting()
    client.watching_channel.value = SimpleNamespace(name="somechannel")
    wd.watch_selected()
    wd.watch_started()
    wd.watch_finished()
    wd.clock.t += wd.watch_timeout - 1
    assert wd.evaluate(client) is None
    # a send_watch that never returns
    wd.watch_started()
    wd.clock.t += wd.watch_timeout + 1
    reason = wd.evaluate(client)
    assert reason is not None and "somechannel" in reason and "in flight" in reason


def test_not_watching_is_not_a_watch_stall(wd):
    client = make_client()
    wd.evaluate(client)
    wd.main_woken()
    wd.main_waiting()
    wd.clock.t += wd.watch_timeout * 3
    assert wd.evaluate(client) is None


def test_zero_disables_checks(monkeypatch):
    monkeypatch.setenv("WATCHDOG_MAIN_TIMEOUT", "0")
    monkeypatch.setenv("WATCHDOG_IDLE_TIMEOUT", "0")
    monkeypatch.setenv("WATCHDOG_WATCH_TIMEOUT", "0")
    clock = Clock()
    w = Watchdog(clock=clock)
    client = make_client()
    client.watching_channel.value = SimpleNamespace(name="x")
    w.evaluate(client)
    w.main_woken()
    clock.t += 10**7
    assert w.evaluate(client) is None


def test_tracked_event_reports_wait_and_wake(wd):
    async def scenario():
        ev = _TrackedEvent(wd)
        wd.main_woken()
        waiter = asyncio.create_task(ev.wait())
        await asyncio.sleep(0)
        assert wd.main_busy_since is None  # parked on the event == not busy
        ev.set()
        await waiter
        assert wd.main_busy_since is not None

    asyncio.run(scenario())


def test_install_patches_core_classes():
    from webui.watchdog import install
    import twitch
    import channel

    install()
    assert getattr(twitch.Twitch, "_watchdog_installed", False)
    assert channel.Channel.send_watch.__wrapped__ is not None
    install()  # idempotent
