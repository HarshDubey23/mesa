"""Tests for piecewise-linear states and their thresholds."""

import copy
import gc
import math
import pickle
import weakref

import pytest

from mesa import Agent, Model
from mesa.experimental.states import ContinuousState
from mesa.time import Schedule


class Sheep(Agent):
    """Loses energy at a settable rate and records when it gets hungry."""

    def __init__(self, model, energy=100, rate=-1, limit=20):
        """Start with the given energy, rate and limit."""
        super().__init__(model)
        self.fired = []
        self.new_rate = None
        self.energy = ContinuousState(model, energy, rate=rate)
        self.hungry = self.energy.when_below(limit, self.on_hungry)

    def on_hungry(self):
        """Record the time and energy, then change the rate if asked to."""
        self.fired.append((self.model.time, self.energy.value))
        if self.new_rate is not None:
            self.energy.rate = self.new_rate


@pytest.fixture
def model():
    """Create an independent model for each test."""
    return Model(rng=1)


def test_value_and_rate(model):
    """Changing the value keeps the rate, and the other way around."""
    model.run_for(3)
    energy = ContinuousState(model, 10)
    model.run_for(3)
    assert energy.value == 10
    energy.rate = -1
    model.run_for(2)
    assert energy.value == 8
    energy.value += 12
    model.run_for(1)
    assert (energy.value, energy.rate) == (19, -1)


def test_fires_once_per_crossing(model):
    """A threshold fires again only after the value was back on the other side."""
    sheep = Sheep(model)
    model.run_for(90)
    assert sheep.fired == [(80, 20)]
    sheep.energy.rate = -2  # still below
    model.run_for(5)
    assert len(sheep.fired) == 1
    sheep.energy.rate = 10  # 0 -> 50 in 5
    model.run_for(5)
    sheep.energy.rate = -10
    model.run_for(10)
    assert sheep.fired == [(80, 20), (103, 20)]


def test_compute_value(model):
    """The value at another time follows from the last change."""
    energy = ContinuousState(model, 10, rate=-2)
    model.run_for(1)
    assert [energy.compute_value(time) for time in (0, 1.5, 4)] == [10, 7, 2]
    energy.rate = 1
    assert (energy.compute_value(3), energy.value) == (10, 8)


class Tide(ContinuousState):
    """A value that doesn't follow a straight line, and turns around by itself."""

    def compute_value(self, time):
        """Return the height of the water at a time."""
        return math.cos(math.pi * time)

    def compute_delay(self, limit, *, rising):
        """Return how long it takes until the water next rises or falls to 0."""
        return ((1.5 if rising else 0.5) - self.model.time) % 2 or 2


def test_value_that_turns_around(model):
    """The limit is reached again and again, without a change in between."""
    sheep = Sheep(model)
    tide = Tide(model, 1)
    tide.when_below(0, sheep.on_hungry)
    tide.when_above(0, sheep.on_hungry)
    model.run_for(5)
    tide.rate = 1  # doesn't call on_hungry again, as the limit was already reached
    model.run_for(0.25)
    assert [time for time, _ in sheep.fired] == [0.5, 1.5, 2.5, 3.5, 4.5]


def test_when_above(model):
    """A rising threshold ignores a falling value."""
    sheep = Sheep(model, limit=-math.inf)
    sheep.energy.when_above(110, sheep.on_hungry)
    model.run_for(10)
    sheep.energy.rate = 1
    model.run_for(30)
    assert sheep.fired == [(30, 110)]


@pytest.mark.parametrize("rate", [-1, 0, 1])
def test_jump_over_the_limit(model, rate):
    """Assigning a value past the limit fires once, with that value."""
    sheep = Sheep(model, energy=22, rate=rate)
    sheep.energy.value -= 5
    assert sheep.fired == []  # runs as an event, not inside the assignment
    model.run_for(1)
    sheep.energy.value -= 5
    model.run_for(1)
    assert sheep.fired == [(0, 17)]


def test_jump_undone_before_the_event(model):
    """Only the value at the end of the current event counts."""
    sheep = Sheep(model, energy=22, rate=0)
    sheep.energy.value = 10
    sheep.energy.value = 30
    model.run_for(1)
    assert sheep.fired == []


def test_past_the_limit_at_creation(model):
    """A threshold waits for the value to reach the limit from the other side."""
    sheep = Sheep(model, energy=20)
    model.run_for(5)
    assert sheep.fired == []
    sheep.energy.value = 30
    model.run_for(20)
    assert sheep.fired == [(15, 20)]


def test_change_limit(model):
    """A new limit moves the crossing, and fires if it passes the value."""
    sheep = Sheep(model)
    sheep.hungry.limit = 95
    model.run_for(10)
    assert sheep.fired == [(5, 95)]
    sheep.hungry.limit = -math.inf
    model.run_for(10)
    sheep.hungry.limit = 85
    model.run_for(10)
    assert sheep.fired == [(5, 95), (20, 80)]


def test_cancel(model):
    """A canceled threshold never fires and can't be changed."""
    sheep = Sheep(model)
    assert sheep.hungry.cancel()
    assert not sheep.hungry.cancel()
    with pytest.raises(ValueError, match="canceled"):
        sheep.hungry.limit = 50
    sheep.energy.value = 10
    model.run_for(100)
    assert sheep.fired == []


@pytest.mark.parametrize("rate_at_4", [-0.2, 0])
def test_rate_change_when_the_limit_is_reached(model, rate_at_4):
    """An event just before the crossing can't make it disappear."""

    class Restless(Sheep):
        def step(self):
            rates = {1: -0.2, 2: -0.3, 3: -0.2, 4: rate_at_4}
            self.energy.rate = rates.get(self.model.time, -0.3)

    # Energy reads exactly 2 at t=4, but the crossing is scheduled just after it
    sheep = Restless(model, energy=3, rate=-0.3, limit=2)
    model.schedule_recurring(sheep.step, Schedule(interval=1, start=1))
    model.run_for(8)
    assert sheep.fired == [(4, 2)]


def test_callback_changing_the_rate_fires_once():
    """Rounding of the event time can't make one crossing fire twice."""
    for i in range(1, 50):
        model = Model(rng=1)
        model.run_for(i / 7)
        sheep = Sheep(model, energy=1, rate=-i / 11, limit=0.1)
        sheep.new_rate = -i / 22
        model.run_for(20)
        assert [energy for _, energy in sheep.fired] == [0.1]


def test_two_thresholds_at_the_same_limit(model):
    """Both fire when the first callback changes the rate."""
    sheep = Sheep(model)
    sheep.new_rate = -0.5
    sheep.energy.when_below(20, sheep.on_hungry)
    model.run_for(100)
    assert sheep.fired == [(80, 20), (80, 20)]


def test_removed_agent(model):
    """A removed agent isn't called, warned about, or kept in memory."""
    sheep = Sheep(model)
    sheep.remove()
    ref = weakref.ref(sheep)
    del sheep
    gc.collect()
    assert ref() is None
    model.run_for(100)

    kept = Sheep(model)
    kept.remove()
    model.run_for(100)
    assert kept.fired == []


@pytest.mark.parametrize(
    "copy_model",
    [copy.deepcopy, lambda m: pickle.loads(pickle.dumps(m))],  # noqa: S301
)
def test_copy(model, copy_model):
    """A copied model runs on its own."""
    sheep = Sheep(model)
    model.run_for(10)
    other = copy_model(model)
    clone = next(iter(other.agents))
    clone.energy.rate = -2
    model.run_for(80)
    other.run_for(80)
    assert sheep.fired == [(80, 20)]
    assert clone.fired == [(45, 20)]


def test_stopped_model(model):
    """States can be read and changed on a stopped model, but nothing is scheduled."""
    sheep = Sheep(model)
    model.run_for(10)
    model.stop()
    assert sheep.energy.value == 90

    sheep.energy.value = 50
    sheep.energy.rate = -2
    sheep.hungry.limit = 30
    assert (sheep.energy.value, sheep.energy.rate) == (50, -2)
    assert Sheep(model).energy.value == 100
    assert sheep.hungry._event is None


def test_validation(model):
    """A rejected assignment changes nothing."""
    sheep = Sheep(model)
    with pytest.raises(ValueError, match="finite"):
        sheep.energy.rate = math.inf
    with pytest.raises(ValueError, match="finite"):
        sheep.energy.value = math.nan
    with pytest.raises(ValueError, match="NaN"):
        sheep.hungry.limit = math.nan
    with pytest.raises(ValueError, match="NaN"):
        sheep.energy.when_below(math.nan, sheep.on_hungry)
    model.run_for(100)
    assert sheep.fired == [(80, 20)]
