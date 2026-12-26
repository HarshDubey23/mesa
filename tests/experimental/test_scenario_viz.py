"""Tests for looking at the runs of a sweep again."""

import threading
import time
import warnings

import ipyvuetify as vw
import pandas as pd
import pytest
import solara

from mesa import Agent, Model
from mesa.experimental.data_collection import Recorder
from mesa.experimental.scenario_viz import ScenarioViz, _is_same
from mesa.experimental.scenarios import (
    DiskStore,
    RunConfiguration,
    Scenario,
    run_scenarios,
)
from mesa.experimental.scenarios.exceptions import FailureInfo, FailureOrigin


class HerdScenario(Scenario):
    """How many sheep there are, and how many can be on the field."""

    n: int = 5
    limit: int = 1000


class Herd(Model):
    """Sheep that sometimes have a lamb. Fails when the field is full."""

    chance = 0.2

    def __init__(self, scenario=HerdScenario):
        """Create the sheep and record how many there are."""
        super().__init__(scenario=scenario)
        self.data_recorder = Recorder(self)
        self.data_recorder.record(self.states.track_model("herd", "size"))
        Agent.create_agents(self, scenario.n)

    @property
    def size(self):
        """The number of sheep."""
        return len(self.agents)

    def step(self):
        """Give some sheep a lamb."""
        for _ in range(self.size):
            if self.random.random() < self.chance:
                Agent(self)
        if self.size > self.scenario.limit:
            raise RuntimeError("the field is full")


class Size:
    """Shows and remembers the size of the herd."""

    window = 1

    def __init__(self):
        """Nothing is drawn yet."""
        self.drawn = {}

    def connect(self, model):
        """Read the size for every entry."""
        return lambda: (model.time, model.size)

    def draw(self, history):
        """Show the last size."""
        self.drawn.update(history)
        solara.Text(f"Time {history[-1][0]:g}, {history[-1][1]} sheep")


def wait_until(condition, timeout=30):
    """Wait for something another thread does."""
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.005)


class Page:
    """A rendered ScenarioViz."""

    def __init__(self, store, config, **kwargs):
        """Render the page, with nothing shown yet."""
        self.size = Size()
        page = ScenarioViz(store, config, [self.size], play_interval=1, **kwargs)
        _, self.rc = solara.render(page, handle_error=False)

    def show(self, row):
        """Choose a run from the list, and wait for its start."""
        self.size.drawn.clear()
        self.list.v_model = self.list.items[row]
        wait_until(lambda: 0 in self.size.drawn)

    def click(self, label):
        """Click a button once it can be clicked."""

        def button():
            buttons = self.rc.find(vw.Btn).widgets
            return next((b for b in buttons if b.children[0] == label), None)

        wait_until(lambda: button() and not button().disabled)
        button().click()

    @property
    def list(self):
        """The list with the runs."""
        return self.rc.find(vw.Autocomplete).widget

    @property
    def alerts(self):
        """The texts of all messages."""
        return [str(alert.children) for alert in self.rc.find(vw.Alert).widgets]

    def wait_for(self, text):
        """Wait for a message."""
        wait_until(lambda: any(text in alert for alert in self.alerts))


@pytest.fixture
def make_page():
    """Render pages that are closed with the test."""
    pages = []

    def _make(*args, **kwargs):
        pages.append(Page(*args, **kwargs))
        return pages[-1]

    yield _make
    for page in pages:
        page.rc.close()


CONFIG = RunConfiguration(Herd, until=8)


def sweep(design, store=None):
    """Run every row of the design twice."""
    scenarios = HerdScenario.from_dataframe(pd.DataFrame(design), rng=1, replications=2)
    return run_scenarios(scenarios, CONFIG, store=store, progress=False)


def test_a_run_from_disk_is_the_same_again(make_page, tmp_path):
    """The page shows what the sweep recorded, for the replication that was chosen."""
    with sweep({"n": [5, 10]}, DiskStore(tmp_path / "sweep")) as store:
        herds = [store.retrieve_output(run)["herd"] for run in store.succeeded()]
    page = make_page(DiskStore.from_directory(tmp_path / "sweep", HerdScenario), CONFIG)

    # The limit is the same for all runs, so it isn't in the names
    assert page.list.items[3] == "scenario 1, replication 1, SUCCEEDED, n=10"
    for row in (3, 2):
        page.show(row)
        assert not page.alerts
        page.click("▶")
        page.wait_for("same as in the sweep")
        wait_until(lambda: 8 in page.size.drawn)
        expected = dict(zip(herds[row]["time"], herds[row]["size"]))
        assert page.size.drawn == expected
    assert not herds[2].equals(herds[3])


def test_a_failed_run_comes_first_and_is_shown_up_to_the_error(make_page):
    """That is how to find out what went wrong in it."""
    with pytest.warns(UserWarning, match="failed"):
        store = sweep({"n": [5, 10], "limit": [1000, 12]})
    page = make_page(store, CONFIG)
    assert page.list.items == [
        "scenario 1, replication 0, FAILED, n=10, limit=12",
        "scenario 1, replication 1, FAILED, n=10, limit=12",
        "scenario 0, replication 0, SUCCEEDED, n=5, limit=1000",
        "scenario 0, replication 1, SUCCEEDED, n=5, limit=1000",
    ]

    page.show(0)
    page.wait_for("In the sweep: ")
    page.click("▶")
    page.wait_for("error in model: the field is full")
    sizes = list(page.size.drawn.values())
    assert sizes[0] == 10
    assert max(sizes) <= 12


def test_going_to_the_end_skips_the_drawing(make_page):
    """So that an error late in a long run can be found, and what came before it."""
    page = make_page(sweep({"n": [5]}), CONFIG)
    page.show(0)
    page.click("End")
    page.wait_for("same as in the sweep")
    wait_until(lambda: 8 in page.size.drawn)
    # The page itself changes three times: it starts, compares, and ends
    assert len(page.size.drawn) <= 4
    page.click("Back")
    wait_until(lambda: 7 in page.size.drawn)


def test_render_interval_shows_fewer_times_of_the_same_run(make_page):
    """The run is still the one of the sweep, only fewer of its times are drawn."""
    page = make_page(sweep({"n": [5]}), CONFIG, render_interval=3)
    page.show(0)
    page.click("▶")
    page.wait_for("same as in the sweep")
    wait_until(lambda: 8 in page.size.drawn)
    assert list(page.size.drawn) == [0, 3, 6, 8]


def test_a_changed_model_is_noticed(make_page, monkeypatch):
    """Another run than the one in the sweep doesn't pass for it."""
    store = sweep({"n": [5]})
    monkeypatch.setattr(Herd, "chance", 0.5)
    page = make_page(store, CONFIG)
    page.show(0)
    page.click("▶")
    page.wait_for(
        "outcomes are different: herd. The model or its settings have changed"
    )


def test_a_failed_run_that_ends_now_is_noticed(make_page, monkeypatch):
    """Without its error it isn't the run of the sweep either."""
    with pytest.warns(UserWarning, match="failed"):
        store = sweep({"n": [10], "limit": [12]})
    monkeypatch.setattr(Herd, "chance", 0)
    page = make_page(store, CONFIG)
    page.show(0)
    page.click("▶")
    page.wait_for("without the error. The model or its settings have changed")


@pytest.mark.parametrize(
    ("limit", "problem"), [(12, "without the error"), (1000, "are different: herd")]
)
def test_a_component_that_changes_the_run_is_noticed(
    make_page, monkeypatch, limit, problem
):
    """The model is still the same then, and the page says so."""

    def connect(self, model):
        def read():
            model.chance = 0
            return model.time, model.size

        return read

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the runs that fail
        store = sweep({"n": [10], "limit": [limit]})
    monkeypatch.setattr(Size, "connect", connect)
    page = make_page(store, CONFIG)
    page.show(0)
    page.click("▶")
    page.wait_for(f"{problem}. Without the page it still repeats")


def test_a_run_that_could_not_be_stored_is_not_compared(make_page):
    """Its model ran to the end, so there is no error to find."""
    store = sweep({"n": [5]})
    failure = FailureInfo(FailureOrigin.WRITING, "OSError", "disk full", "")
    store.mark_failed(next(iter(store.succeeded())), failure)
    page = make_page(store, CONFIG)
    page.show(0)
    page.click("▶")
    wait_until(lambda: 8 in page.size.drawn)
    assert len(page.alerts) == 1
    assert "disk full" in page.alerts[0]


def test_a_reset_run_is_not_compared(make_page):
    """It ended too early, so its outcomes say nothing. The new one is compared."""
    page = make_page(sweep({"n": [5]}), CONFIG)
    page.show(0)
    old = [t for t in threading.enumerate() if t.name == "mesa-model"]
    page.click("Reset")
    wait_until(lambda: not any(thread.is_alive() for thread in old))
    assert not page.alerts
    page.click("▶")
    page.wait_for("same as in the sweep")


def test_a_reset_removes_the_result_of_the_run_before(make_page):
    """The new run hasn't ended yet, so nothing is known about it."""
    page = make_page(sweep({"n": [5]}), CONFIG)
    page.show(0)
    page.click("End")
    page.wait_for("same as in the sweep")
    page.click("Reset")
    wait_until(lambda: not page.alerts)
    page.click("End")
    page.wait_for("same as in the sweep")


def test_another_run_ends_the_one_before(make_page):
    """Its thread ends, and it isn't compared."""
    page = make_page(sweep({"n": [5]}), CONFIG)
    page.show(0)
    old = [t for t in threading.enumerate() if t.name == "mesa-model"]
    page.show(1)
    wait_until(lambda: not any(thread.is_alive() for thread in old))
    assert not page.alerts


@pytest.mark.parametrize(
    ("frame", "stored", "same"),
    [
        ({"a": [1, 2]}, {"a": [1, 2]}, True),
        ({"a": [1, 2]}, {"a": [1, 3]}, False),
        ({"a": [1, 2]}, {"a": [1]}, False),
        # What a store on disk can change
        ({"a": [1]}, {"a": [1.0]}, True),
        ({"a": [(1, 2)]}, {"a": [[1, 2]]}, True),
        ({"a": [None]}, {"a": [float("nan")]}, True),
        ({"a": [1]}, {"a": [1], "of_another_run": [None]}, True),
        # What it can't
        ({"a": [1.5]}, {"a": [1]}, False),
        ({"a": ["x"]}, {"a": [1]}, False),
        ({"a": [1], "new": [1]}, {"a": [1]}, False),
        ({"a": [1]}, {"a": [1], "lost": [1]}, False),
    ],
)
def test_comparing_with_stored_data(frame, stored, same):
    """Only a change of the values counts, not one of how they are stored."""
    stored = pd.DataFrame({"scenario_id": 0, "replication_id": 0, **stored})
    assert _is_same(pd.DataFrame(frame), stored) is same
