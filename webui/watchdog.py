"""
Stall watchdog for the WebUI build.

The Docker HEALTHCHECK used to report healthy as long as the state machine had
not reached ``State.EXIT``. The web server shares the event loop with the
miner, so it stays responsive even when the miner itself is parked forever on
an ``await`` that never returns (a request stuck in its retry loop, a
websocket that never reconnects, ...). In that situation nothing progresses,
the hourly maintenance reload never gets scheduled, and the container stays
"healthy" until someone restarts it by hand.

This module tracks forward progress of the two loops that matter and reports
a stall when either stops moving:

* main state machine (``Twitch._run``): busy for too long without getting back
  to waiting on ``_state_change``, or not woken up at all for too long while
  logged in (the maintenance task wakes it at least once an hour);
* watch loop (``Twitch._watch_loop``): a channel is being watched, but no
  ``Channel.send_watch`` call has started or finished for too long.

Everything is done via monkey-patches so the core files stay untouched.

Tunables (environment variables, seconds, ``0`` disables the check):

* ``WATCHDOG_MAIN_TIMEOUT``  (default 1200) - main loop busy without returning
* ``WATCHDOG_IDLE_TIMEOUT``  (default 7200) - main loop not woken while logged in
* ``WATCHDOG_WATCH_TIMEOUT`` (default 600)  - no watch activity while watching
* ``WATCHDOG_INTERVAL``      (default 30)   - how often the watchdog evaluates
* ``WATCHDOG_EXIT_ON_STALL`` (default 0)    - if 1, exit the process on a stall
  so a plain ``restart:`` policy recovers without autoheal
"""

from __future__ import annotations

import io
import os
import sys
import asyncio
import logging
from time import monotonic
from functools import wraps
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from twitch import Twitch


logger = logging.getLogger("TwitchDrops")


def _env_seconds(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        print(f"WARNING: {name} must be a number of seconds, got {raw!r}; using {default}")
        return default
    return max(0.0, value)


class Watchdog:
    def __init__(self, *, clock=monotonic) -> None:
        self._clock = clock
        self.main_timeout = _env_seconds("WATCHDOG_MAIN_TIMEOUT", 1200)
        self.idle_timeout = _env_seconds("WATCHDOG_IDLE_TIMEOUT", 7200)
        self.watch_timeout = _env_seconds("WATCHDOG_WATCH_TIMEOUT", 600)
        self.interval = _env_seconds("WATCHDOG_INTERVAL", 30) or 30
        self.exit_on_stall = os.environ.get("WATCHDOG_EXIT_ON_STALL", "0").lower() in (
            "1", "true", "yes", "on"
        )
        # main loop
        self.main_task: asyncio.Task[Any] | None = None
        self.main_busy_since: float | None = None
        self.main_last_wake: float | None = None
        # watch loop
        self.watch_activity: float | None = None
        self.watch_in_flight_since: float | None = None
        # login tracking, so time spent waiting for the user to log in doesn't count
        self.logged_in_since: float | None = None
        # last evaluation result
        self.stall_reason: str | None = None
        self._reported: bool = False

    # progress hooks, called from the patches below
    def main_started(self) -> None:
        try:
            self.main_task = asyncio.current_task()
        except RuntimeError:
            self.main_task = None
        self.main_busy_since = self._clock()

    def main_waiting(self) -> None:
        self.main_busy_since = None

    def main_woken(self) -> None:
        now = self._clock()
        self.main_busy_since = now
        self.main_last_wake = now

    def watch_started(self) -> None:
        now = self._clock()
        self.watch_activity = now
        self.watch_in_flight_since = now

    def watch_finished(self) -> None:
        self.watch_activity = self._clock()
        self.watch_in_flight_since = None

    def watch_selected(self) -> None:
        self.watch_activity = self._clock()

    def evaluate(self, client: Twitch) -> str | None:
        now = self._clock()
        logged_in = client._auth_state._logged_in.is_set()
        if not logged_in:
            self.logged_in_since = None
            return None
        if self.logged_in_since is None:
            self.logged_in_since = now

        def since(ts: float | None) -> float:
            # elapsed time, never counting the time before we were logged in
            assert self.logged_in_since is not None
            return now - max(ts if ts is not None else now, self.logged_in_since)

        if self.main_timeout and self.main_busy_since is not None:
            busy = since(self.main_busy_since)
            if busy > self.main_timeout:
                return (
                    f"main loop stuck in state {client._state.name} "
                    f"for {int(busy)}s (limit {int(self.main_timeout)}s)"
                )
        if self.idle_timeout and self.main_busy_since is None:
            idle = since(self.main_last_wake)
            if idle > self.idle_timeout:
                return (
                    f"main loop not woken for {int(idle)}s (limit {int(self.idle_timeout)}s); "
                    "hourly maintenance reload is not running"
                )
        if self.watch_timeout and client.watching_channel.has_value():
            reference = self.watch_activity
            if reference is None:
                # watching, but we never saw any activity - count from login
                reference = self.logged_in_since
            stale = since(reference)
            if stale > self.watch_timeout:
                channel = client.watching_channel.get_with_default(None)
                name = getattr(channel, "name", "?")
                what = "in flight" if self.watch_in_flight_since is not None else "attempted"
                return (
                    f"watch loop stalled on channel {name}: no watch request {what} "
                    f"for {int(stale)}s (limit {int(self.watch_timeout)}s)"
                )
        return None

    def _dump_stacks(self, client: Twitch) -> str:
        out = io.StringIO()
        tasks = [("main", self.main_task), ("watch", client._watching_task)]
        for label, task in tasks:
            if task is None or task.done():
                continue
            out.write(f"--- {label} task stack ---\n")
            task.print_stack(file=out)
        return out.getvalue()

    async def run(self, get_client) -> None:
        while True:
            await asyncio.sleep(self.interval)
            client = get_client()
            if client is None:
                continue
            try:
                reason = self.evaluate(client)
            except Exception:
                logger.exception("Watchdog evaluation failed")
                continue
            self.stall_reason = reason
            if reason is None:
                if self._reported:
                    logger.warning("Watchdog: miner recovered from stall")
                self._reported = False
                continue
            if not self._reported:
                self._reported = True
                msg = f"Watchdog: miner stalled - {reason}"
                logger.error(msg + "\n" + self._dump_stacks(client))
                try:
                    client.print(msg)
                except Exception:
                    pass
            if self.exit_on_stall:
                logger.error("Watchdog: WATCHDOG_EXIT_ON_STALL is set, exiting")
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(2)


watchdog = Watchdog()


class _TrackedEvent(asyncio.Event):
    """``_state_change`` replacement that reports when the main loop waits / wakes."""

    def __init__(self, wd: Watchdog) -> None:
        super().__init__()
        self._wd = wd

    async def wait(self):  # type: ignore[override]
        self._wd.main_waiting()
        try:
            return await super().wait()
        finally:
            self._wd.main_woken()


def install(wd: Watchdog = watchdog) -> None:
    import twitch as _twitch
    import channel as _channel

    Twitch = _twitch.Twitch
    if getattr(Twitch, "_watchdog_installed", False):
        return
    Twitch._watchdog_installed = True  # type: ignore[attr-defined]

    orig_init = Twitch.__init__

    @wraps(orig_init)
    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        tracked = _TrackedEvent(wd)
        if self._state_change.is_set():
            tracked.set()
        self._state_change = tracked

    Twitch.__init__ = __init__  # type: ignore[method-assign]

    orig_run = Twitch._run

    @wraps(orig_run)
    async def _run(self, *args, **kwargs):
        wd.main_started()
        return await orig_run(self, *args, **kwargs)

    Twitch._run = _run  # type: ignore[method-assign]

    orig_watch = Twitch.watch

    @wraps(orig_watch)
    def watch(self, *args, **kwargs):
        wd.watch_selected()
        return orig_watch(self, *args, **kwargs)

    Twitch.watch = watch  # type: ignore[method-assign]

    orig_send_watch = _channel.Channel.send_watch

    @wraps(orig_send_watch)
    async def send_watch(self, *args, **kwargs):
        wd.watch_started()
        try:
            return await orig_send_watch(self, *args, **kwargs)
        finally:
            wd.watch_finished()

    _channel.Channel.send_watch = send_watch  # type: ignore[method-assign]
