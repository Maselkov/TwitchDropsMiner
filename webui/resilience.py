"""
Self-recovery patches for hangs the watchdog (webui/watchdog.py) would
otherwise only be able to report.

All of these turn an indefinite wait into an in-process reload, the same
reload the app already does on its own every hour, so the miner recovers
without a container restart. The watchdog remains the last line of defence.

1. Request deadline. ``Twitch.request`` / ``Twitch.gql_request`` retry
   forever on connection errors and 5xx. ``gql_request`` does it while
   holding the GQL rate limiter, so one stuck request blocks every other GQL
   call. After ``RESILIENCE_REQUEST_DEADLINE`` seconds of retrying, a reload
   is requested instead.
2. Websocket start timeout. ``WebsocketPool.start`` waits for every
   websocket to connect with no timeout; if a websocket's handler task exits
   silently (e.g. its session got closed) it waits forever. After
   ``RESILIENCE_WS_START_TIMEOUT`` seconds, a reload is requested.
3. Maintenance fallback. The hourly reload is only scheduled at the end of
   ``fetch_inventory``. If the inventory hasn't been fetched for
   ``RESILIENCE_MAINTENANCE_FALLBACK`` seconds while the main loop is idle,
   an inventory fetch is triggered directly.

A value of ``0`` disables the corresponding patch.
"""

from __future__ import annotations

import asyncio
import logging
from time import monotonic
from functools import wraps
from typing import TYPE_CHECKING

from webui.watchdog import Watchdog, watchdog, _env_seconds

if TYPE_CHECKING:
    from twitch import Twitch


logger = logging.getLogger("TwitchDrops")

REQUEST_DEADLINE = _env_seconds("RESILIENCE_REQUEST_DEADLINE", 600)
WS_START_TIMEOUT = _env_seconds("RESILIENCE_WS_START_TIMEOUT", 300)
MAINTENANCE_FALLBACK = _env_seconds("RESILIENCE_MAINTENANCE_FALLBACK", 4200)


def request_reload(client: Twitch | None, reason: str):
    """
    Ask the main loop to reload and return the exception to raise at the call site.

    Setting State.RESTART covers the case where the caller is a side task
    (e.g. the watch loop): task_wrapper swallows ReloadRequest there, so the
    main loop has to be told separately. When the caller *is* the main loop,
    the raised ReloadRequest unwinds it straight into Twitch.run's reload path.
    """
    from constants import State
    from exceptions import ReloadRequest

    logger.error(f"Resilience: {reason} - reloading")
    if client is not None:
        if client._state is not State.EXIT:
            client.change_state(State.RESTART)
    return ReloadRequest()


def make_deadline_backoff(base_cls, get_client, deadline: float, clock=monotonic):
    class DeadlineBackoff(base_cls):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._started = clock()

        def __next__(self) -> float:
            if deadline and clock() - self._started > deadline:
                raise request_reload(
                    get_client(),
                    f"request kept failing for over {int(deadline)}s",
                )
            return super().__next__()

    DeadlineBackoff.__name__ = base_cls.__name__
    DeadlineBackoff.__qualname__ = base_cls.__qualname__
    return DeadlineBackoff


class MaintenanceFallback:
    def __init__(self, wd: Watchdog, timeout: float, *, clock=monotonic) -> None:
        self._wd = wd
        self._clock = clock
        self.timeout = timeout
        self.last_inventory: float | None = None

    def inventory_fetched(self) -> None:
        self.last_inventory = self._clock()

    def check(self, client: Twitch) -> bool:
        """Trigger an inventory fetch if overdue. Returns True when triggered."""
        from constants import State

        if not self.timeout or not client._auth_state._logged_in.is_set():
            return False
        if client._state in (State.EXIT, State.RESTART):
            return False
        if self._wd.main_busy_since is not None:
            # main loop is working (or stuck - that's the watchdog's job)
            return False
        now = self._clock()
        if self.last_inventory is None:
            self.last_inventory = now
            return False
        if now - self.last_inventory <= self.timeout:
            return False
        logger.warning(
            "Resilience: inventory not refreshed for "
            f"{int(now - self.last_inventory)}s, hourly maintenance seems dead - "
            "triggering inventory fetch"
        )
        # don't fire again until the next fetch completes or another period passes
        self.last_inventory = now
        client.change_state(State.INVENTORY_FETCH)
        return True

    async def run(self, get_client, interval: float = 60) -> None:
        while True:
            await asyncio.sleep(interval)
            client = get_client()
            if client is None:
                continue
            try:
                self.check(client)
            except Exception:
                logger.exception("Maintenance fallback check failed")


maintenance_fallback = MaintenanceFallback(watchdog, MAINTENANCE_FALLBACK)


def wrap_pool_start(orig_start):
    @wraps(orig_start)
    async def start(self, *args, **kwargs):
        try:
            return await asyncio.wait_for(
                orig_start(self, *args, **kwargs), timeout=WS_START_TIMEOUT
            )
        except asyncio.TimeoutError:
            raise request_reload(
                self._twitch,
                f"websocket did not connect within {int(WS_START_TIMEOUT)}s",
            ) from None

    return start


def install(wd: Watchdog = watchdog, fallback: MaintenanceFallback = maintenance_fallback):
    import twitch as _twitch

    Twitch = _twitch.Twitch
    if getattr(Twitch, "_resilience_installed", False):
        return
    Twitch._resilience_installed = True  # type: ignore[attr-defined]

    def get_client():
        return wd.client

    # 1. request deadline: only the twitch module's backoff (request / gql_request);
    # the websocket module keeps its own unbounded reconnect backoff.
    if REQUEST_DEADLINE:
        _twitch.ExponentialBackoff = make_deadline_backoff(  # type: ignore[misc]
            _twitch.ExponentialBackoff, get_client, REQUEST_DEADLINE
        )

    # 2. websocket start timeout
    if WS_START_TIMEOUT:
        pool_cls = _twitch.WebsocketPool
        pool_cls.start = wrap_pool_start(pool_cls.start)  # type: ignore[method-assign]

    # 3. maintenance fallback bookkeeping
    orig_fetch_inventory = Twitch.fetch_inventory

    @wraps(orig_fetch_inventory)
    async def fetch_inventory(self, *args, **kwargs):
        result = await orig_fetch_inventory(self, *args, **kwargs)
        fallback.inventory_fetched()
        return result

    Twitch.fetch_inventory = fetch_inventory  # type: ignore[method-assign]
