"""Piecewise-linear states and events when they reach a limit."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

from mesa.time import Event

if TYPE_CHECKING:
    from mesa import Model


class ContinuousState:
    """A value that changes at a constant rate between explicit changes.

    Assign ``value`` or ``rate`` to change either one at the current model time;
    the other keeps its current value.
    """

    def __init__(self, model: Model, value: float, rate: float = 0.0) -> None:
        """Start at the current model time.

        Args:
            model: The model whose time the state follows
            value: The value at the current model time
            rate: The change in value per unit of time
        """
        self.model = model
        self._thresholds: list[Threshold] = []
        self._set(value, rate)

    @property
    def value(self) -> float:
        """The value at the current model time."""
        return self.compute_value(self.model.time)

    @value.setter
    def value(self, value: float) -> None:
        self._change(value, self._rate)

    @property
    def rate(self) -> float:
        """The change in value per unit of time."""
        return self._rate

    @rate.setter
    def rate(self, rate: float) -> None:
        self._change(self.value, rate)

    def compute_value(self, time: float) -> float:
        """Return the value at a time since the last change, if nothing else changes."""
        return self._value + self._rate * (time - self._since)

    def compute_delay(self, limit: float, *, rising: bool) -> float:
        """Return how long it takes until the value next rises or falls to ``limit``.

        Returns infinity if that doesn't happen without another change. A value that
        is at the limit now, or already past it, first has to come back.
        """
        if self._rate == 0 or (self._rate > 0) != rising:
            return math.inf
        delay = (limit - self.value) / self._rate
        return delay if delay > 0 else math.inf

    def when_below(self, limit: float, callback: Callable[[], None]) -> Threshold:
        """Call ``callback`` each time the value falls to ``limit`` or below it.

        See Threshold for when the callback runs.
        """
        return Threshold(self, limit, callback, rising=False)

    def when_above(self, limit: float, callback: Callable[[], None]) -> Threshold:
        """Call ``callback`` each time the value rises to ``limit`` or above it.

        See Threshold for when the callback runs.
        """
        return Threshold(self, limit, callback, rising=True)

    def _set(self, value: float, rate: float) -> None:
        value, rate = float(value), float(rate)
        if not (math.isfinite(value) and math.isfinite(rate)):
            raise ValueError(f"value and rate must be finite, got {value} and {rate}")
        self._value, self._rate, self._since = value, rate, self.model.time

    def _change(self, value: float, rate: float) -> None:
        old = self.value
        self._set(value, rate)
        for threshold in self._thresholds:
            threshold._update(old)

    def __repr__(self) -> str:
        """Show the current value and rate."""
        return f"ContinuousState(value={self.value}, rate={self.rate})"


class Threshold:
    """Calls a function each time a ContinuousState reaches a limit.

    Create one with ``ContinuousState.when_below`` or ``when_above``. It fires when
    the value reaches or passes the limit, whether by its rate, by assigning a value,
    or because the limit itself moved. It then waits until the value has been back on
    the other side before it can fire again. A value that is already at or past the
    limit when the threshold is created doesn't fire.

    The callback runs as an event at that model time, not inside the assignment. If
    the value is moved back before that event runs, the callback isn't called.

    As with ``Model.schedule_event``, the callback is held weakly, so it can't be a
    lambda, and a removed agent's method isn't called.
    """

    def __init__(
        self,
        state: ContinuousState,
        limit: float,
        callback: Callable[[], None],
        *,
        rising: bool,
    ) -> None:
        """Watch ``state``; use ``when_below`` or ``when_above`` instead."""
        self.state = state
        self.rising = rising
        self._limit = self._check(limit)
        # Never queued itself: Event already handles weak callbacks, removed
        # agents and copying.
        self._callback = Event(state.model.time, callback)
        self._event: Event | None = None
        self._armed = False  # has the value been short of the limit since firing?
        state._thresholds.append(self)
        self._update(state.value)

    @property
    def limit(self) -> float:
        """The limit. Infinity is allowed."""
        return self._limit

    @limit.setter
    def limit(self, limit: float) -> None:
        if self not in self.state._thresholds:
            raise ValueError("Cannot change the limit of a canceled threshold")
        limit = self._check(limit)
        value = self.state.value
        self._armed |= self._is_short(value)
        self._limit = limit
        # Store the value as of now, so _fire can tell that the limit moved past it.
        self.state._set(value, self.state.rate)
        self._update(value)

    def cancel(self) -> bool:
        """Stop watching for good. Return False if already canceled."""
        if self not in self.state._thresholds:
            return False
        self.state._thresholds.remove(self)
        self._unschedule()
        return True

    @staticmethod
    def _check(limit: float) -> float:
        limit = float(limit)
        if math.isnan(limit):
            raise ValueError("limit cannot be NaN")
        return limit

    def _is_short(self, value: float) -> bool:
        """Return whether the value still has to move to reach the limit."""
        return value < self._limit if self.rising else value > self._limit

    def _unschedule(self) -> None:
        if self._event is not None:
            self._event.cancel()
            self._event = None

    def _update(self, old: float) -> None:
        """Reschedule after a change, given the value just before it."""
        value = self.state.value
        self._armed |= self._is_short(old) or self._is_short(value)
        self._schedule(passed=self._armed and not self._is_short(value))

    def _schedule(self, *, passed: bool) -> None:
        """Schedule the next call, which is now if a change ``passed`` the limit."""
        self._unschedule()
        state = self.state
        # On a stopped model time doesn't advance anymore, so nothing is reached
        if state.model.stopped:
            return
        delay = 0.0 if passed else state.compute_delay(self._limit, rising=self.rising)
        if math.isfinite(state.model.time + delay):
            self._event = state.model.schedule_event(
                _fire, after=delay, function_args=[self, passed]
            )


def _fire(threshold: Threshold, passed: bool) -> None:
    """Event function that holds the threshold, but not the agent behind its callback."""
    threshold._event = None
    threshold._armed = False
    state = threshold.state
    if not passed:
        # It got here by its rate. Put it exactly on the limit, as rounding of the
        # event time can leave it just short, where it would reach the limit again.
        state._set(threshold.limit, state.rate)
    # A value that can turn around may reach the limit again without another change
    threshold._schedule(passed=False)
    threshold._callback.execute()
