"""Piecewise-linear states and events when they reach a limit."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right, insort
from collections.abc import Callable
from operator import attrgetter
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
        # Sorted by limit, so a change only has to look up the next one, however many
        # there are. Only that crossing is scheduled.
        self._below: list[Threshold] = []
        self._above: list[Threshold] = []
        self._due: set[Threshold] = set()  # reached, but the callback still has to run
        self._created = 0
        self._crossing: Event | None = None
        self._next: Threshold | None = None  # the one that crossing reaches
        self._set(value, rate)

    @property
    def value(self) -> float:
        """The value at the current model time."""
        return self._value + self._rate * (self.model.time - self._since)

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
        self._value, self._rate = self._check(value, rate)
        self._since = self.model.time

    @staticmethod
    def _check(value: float, rate: float) -> tuple[float, float]:
        value, rate = float(value), float(rate)
        if not (math.isfinite(value) and math.isfinite(rate)):
            raise ValueError(f"value and rate must be finite, got {value} and {rate}")
        return value, rate

    def _catch_up(self) -> float:
        """Return the value, after noting the limits it reached at this very moment.

        Their crossing is still scheduled, but the change that follows would lose it.
        """
        value = self.value
        if self._crossing is not None and not self._next._is_short(value):
            self._reach(self._passed(self._value, value))
        self._value, self._since = value, self.model.time
        return value

    def _change(self, value: float, rate: float) -> None:
        value, rate = self._check(value, rate)
        old = self._catch_up()
        self._set(value, rate)
        if self._due:
            for threshold in [t for t in self._due if t._is_short(self._value)]:
                threshold._forget()
        passed = self._passed(old, self._value) if self._value != old else ()
        if self._due or passed:
            self._reach(self._due.union(passed))
        self._schedule()

    def _passed(self, old: float, value: float) -> list[Threshold]:
        """The thresholds a move from ``old`` to ``value`` reaches or passes."""
        if value > old:
            above = self._above
            return above[
                bisect_right(above, old, key=_limit) : bisect_right(
                    above, value, key=_limit
                )
            ]
        below = self._below
        return below[
            bisect_left(below, value, key=_limit) : bisect_left(below, old, key=_limit)
        ]

    def _reach(self, thresholds: list[Threshold]) -> None:
        """Run these callbacks now, in the order the thresholds were created."""
        for threshold in sorted(thresholds, key=lambda t: t._order):
            if threshold._event is not None:
                threshold._event.cancel()
            threshold._event = self.model.schedule_event(
                _fire, after=0, function_args=[threshold]
            )
            self._due.add(threshold)

    def _schedule(self) -> None:
        """Schedule the next crossing."""
        if self._crossing is not None:
            self._crossing.cancel()
            self._crossing = None
        value, rate = self.value, self._rate
        thresholds = self._above if rate > 0 else self._below
        if not thresholds or rate == 0:
            return
        if rate > 0:
            i = bisect_right(thresholds, value, key=_limit)
        else:
            i = bisect_left(thresholds, value, key=_limit) - 1
        if not 0 <= i < len(thresholds):
            return
        self._next = thresholds[i]
        delay = (self._next._limit - value) / rate
        if math.isfinite(self.model.time + delay):
            self._crossing = self.model.schedule_event(
                _cross, after=delay, function_args=[self]
            )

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
        self._event: Event | None = None  # set while the callback is due
        self._canceled = False
        self._order = state._created
        state._created += 1
        state._catch_up()
        insort(self._siblings, self, key=_limit)
        state._schedule()

    @property
    def limit(self) -> float:
        """The limit. Infinity is allowed."""
        return self._limit

    @limit.setter
    def limit(self, limit: float) -> None:
        if self._canceled:
            raise ValueError("Cannot change the limit of a canceled threshold")
        limit = self._check(limit)
        state = self.state
        value = state._catch_up()
        waiting = self._is_short(value)
        self._siblings.remove(self)
        self._limit = limit
        insort(self._siblings, self, key=_limit)
        if self._is_short(value):
            self._forget()
        elif waiting or self._event is not None:
            state._reach([self])
        state._schedule()

    def cancel(self) -> bool:
        """Stop watching for good. Return False if already canceled."""
        if self._canceled:
            return False
        self.state._catch_up()
        self._canceled = True
        self._siblings.remove(self)
        self._forget()
        self.state._schedule()
        return True

    @property
    def _siblings(self) -> list[Threshold]:
        return self.state._above if self.rising else self.state._below

    @staticmethod
    def _check(limit: float) -> float:
        limit = float(limit)
        if math.isnan(limit):
            raise ValueError("limit cannot be NaN")
        return limit

    def _is_short(self, value: float) -> bool:
        """Return whether the value still has to move to reach the limit."""
        return value < self._limit if self.rising else value > self._limit

    def _forget(self) -> None:
        """Don't run the callback after all."""
        if self._event is not None:
            self._event.cancel()
            self._event = None
            self.state._due.remove(self)


_limit = attrgetter("_limit")


def _cross(state: ContinuousState) -> None:
    """The value reaches the next limit by its rate."""
    state._crossing = None
    first = state._next
    limit = first._limit
    # Put it exactly on the limit, as rounding of the event time can leave it just
    # short, where it would reach the limit again.
    before, state._value, state._since = state._value, limit, state.model.time
    others = state._passed(before, limit)
    if len(others) > 1:
        first, *others = sorted(others, key=lambda t: t._order)
        state._reach(others)
    state._schedule()
    first._callback.execute()


def _fire(threshold: Threshold) -> None:
    """Event function that holds the threshold, but not the agent behind its callback."""
    threshold._event = None
    threshold.state._due.remove(threshold)
    threshold._callback.execute()
