"""Tests for a page that starts from a RunConfiguration and a scenario."""

import threading

import ipyvuetify as vw
import numpy as np
import pytest
import solara

from mesa import Model
from mesa.experimental.scenarios import RunConfiguration
from mesa.scenarios import Scenario
from mesa.visualization import CommandConsole, Slider, SolaraViz


class Town(Scenario):
    """A town."""

    people: int = 20
    speed: float = 5.0


class TownModel(Model):
    """A model that keeps what it gets, and draws numbers."""

    made = []  # noqa: RUF012

    def __init__(self, scenario=Town, width=1):
        """Create the model."""
        super().__init__(scenario=scenario)
        self.width = width
        self.tax = 1
        self.draws = [self.scenario.rng.random(), self.random.random()]
        self.made.append(self)

    def step(self):
        """Draw a number."""
        self.draws.append(self.random.random())


CONFIG = RunConfiguration(TownModel, until=10, model_kwargs={"width": 3})
SEED = {"type": "InputText", "label": "Seed"}


class Page:
    """An open page, with its controls by their label."""

    def __init__(self, config=CONFIG, **arguments):
        """Open the page."""
        TownModel.made.clear()
        _, self.rc = solara.render(SolaraViz(config, **arguments), handle_error=False)

    @property
    def model(self):
        """The newest model."""
        return TownModel.made[-1]

    def change(self, label, value):
        """Change a control."""
        for kind in (vw.Slider, vw.TextField):
            for widget in self.rc.find(kind).widgets:
                if widget.label == label:
                    widget.v_model = value
                    if kind is vw.TextField:
                        widget.fire_event("focusout", None)

    def click(self, label):
        """Click a button."""
        self.rc.find(vw.Btn, children=[label]).widget.click()

    def run_in_console(self, command):
        """Type a command in the console, and press Enter."""
        field = self.rc.find(vw.TextField, id="console-input").widget
        field.v_model = command
        field.fire_event("keypress.enter", None)

    @property
    def messages(self):
        """The text of the messages on the page."""
        return [w.children[0] for w in self.rc.find(vw.Alert).widgets]


@pytest.fixture(autouse=True)
def task(mocker):
    """Play only when a test calls ``play``, in its own thread and without waiting."""
    mocker.patch("mesa.visualization.solara_viz.time.sleep")
    # Without a browser there is no sidebar
    mocker.patch("solara.Sidebar", solara.Column)
    return mocker.patch("solara.lab.use_task")


def play(page, task):
    """Press Play, and play until the page pauses."""
    page.click("▶")
    task.call_args.args[0]()
    assert page.rc.find(vw.Btn, children=["▶"]).widgets


def people(**kwargs):
    """Return a control for the number of people."""
    return {"people": Slider("People", min=1, max=50, **kwargs)}


def test_reset_uses_the_controls_and_the_same_random_numbers():
    """Parameters without a control and the other arguments stay as they are."""
    page = Page(scenario=Town(rng=5, speed=2.5), controls=people())
    first = page.model
    assert first.scenario.people == 20
    page.change("People", 30)
    assert page.messages == ["Press Reset to use the new People"]
    assert page.model is first
    page.click("Reset")
    assert page.messages == []
    assert page.model.scenario.people == 30
    assert first.scenario.speed == page.model.scenario.speed == 2.5
    assert first.width == page.model.width == 3
    assert first.draws == page.model.draws == TownModel(Town(rng=5)).draws
    page.rc.close()


def test_a_run_of_an_experiment_can_be_opened():
    """Each model has the numbers of that replication, and Reset repeats it."""
    run = Town(rng=5).spawn_replications(8)[6]
    page = Page(scenario=run, controls={"rng": SEED})
    first = page.model
    page.click("Reset")
    assert page.model is not first
    assert first.scenario.replication_id == page.model.scenario.replication_id == 6
    assert first.draws == page.model.draws == CONFIG.instantiate_model(run).draws
    page.rc.close()


def test_a_control_for_the_seed():
    """It starts empty, which keeps the random numbers of the scenario."""
    page = Page(scenario=Town(rng=5), controls={"rng": SEED})
    assert [w.v_model for w in page.rc.find(vw.TextField).widgets] == [""]
    for seed, rng in (("7", 7), ("0", 0), ("", 5)):
        page.change("Seed", seed)
        page.click("Reset")
        draws = page.model.draws
        assert draws == TownModel(Town(rng=rng)).draws
    page.rc.close()


@pytest.mark.parametrize("button", ["One time unit", "Next time", "Next event", "▶"])
def test_a_changed_control_is_used_before_anything_has_happened(button):
    """The run starts with the values on the page, but a started run continues."""
    page = Page(scenario=Town(rng=5), controls=people())
    page.change("People", 30)
    page.click(button)
    started = page.model
    assert started.scenario.people == 30
    assert page.messages == []
    page.change("People", 40)
    if button != "▶":
        page.click(button)
    assert page.model is started
    assert page.messages == ["Press Reset to use the new People"]
    page.rc.close()


def test_a_live_control_keeps_the_model():
    """A new model would throw the change away."""
    live = {"tax": Slider("Tax", min=0, max=5)}
    page = Page(scenario=Town(rng=5), controls=people(), live_controls=live)
    first = page.model
    page.change("Tax", 4)
    page.change("People", 30)
    page.click("One time unit")
    assert page.model is first
    assert first.tax == 4
    page.rc.close()


def test_the_console_keeps_the_model():
    """A command can have changed the model, so Play doesn't make a new one."""
    page = Page(scenario=Town(rng=5), controls=people(), components=[CommandConsole])
    first = page.model
    page.change("People", 30)
    page.run_in_console("model.tax = 4")
    page.click("One time unit")
    assert page.model is first
    assert first.tax == 4
    page.click("Reset")
    page.change("People", 40)
    page.click("One time unit")
    assert page.model.scenario.people == 40
    page.rc.close()


def test_the_console_waits_until_no_event_is_running(task):
    """A command never sees a step that is only half done."""
    commands = []

    class Halfway(TownModel):
        moving = seen = False

        def step(self):
            self.moving = True
            if self.time == 3:
                command = threading.Thread(
                    target=page.run_in_console, args=("model.seen = model.moving, 1",)
                )
                command.start()
                command.join(0.2)
                commands.append(command)
            self.moving = False

    page = Page(
        RunConfiguration(Halfway, until=10),
        scenario=Town(),
        components=[CommandConsole],
    )
    play(page, task)
    [command] = commands
    command.join(10)
    assert page.model.seen == (False, 1)
    page.rc.close()


def test_the_page_pauses_at_the_end_of_the_configuration(task):
    """The model then has the same state as in an experiment, and can go on."""
    scenario = Town(rng=5)
    page = Page(scenario=scenario, speed=300)  # one block is 30 time units
    play(page, task)
    experiment = CONFIG.instantiate_model(Town(rng=5))
    CONFIG.run_model(experiment)
    page_model = TownModel.made[0]
    assert page_model.time == experiment.time == 10
    assert page_model.draws == experiment.draws
    assert not page_model.stopped

    page.click("One time unit")
    assert page_model.time == 11
    page.rc.close()


def test_own_run_model():
    """The page doesn't use it, and says so."""

    class Warming(RunConfiguration):
        def run_model(self, model):
            pass

    page = Page(Warming(TownModel, until=10), scenario=Town())
    assert page.messages == ["This page doesn't use the run_model of Warming"]
    page.rc.close()


def test_an_array_as_parameter():
    """Arrays have no single answer to whether they changed."""

    class City(Scenario):
        width: object = None
        people: int = 20

    width = np.ones(3)
    for page in (
        Page(scenario=City(width=width, rng=1), controls=people()),
        Page(TownModel(Town()), model_params=people(value=20) | {"width": width}),
    ):
        page.change("People", 30)
        assert page.messages == ["Press Reset to use the new People"]
        page.click("Reset")
        assert page.model.scenario.people == 30
        page.rc.close()


def test_wrong_arguments():
    """They give an error that says what is wrong."""
    with pytest.raises(ValueError, match=r"no parameter for the controls \['persons'\]"):
        Page(scenario=Town(), controls={"persons": Slider("People", min=1, max=50)})
    with pytest.raises(TypeError, match="needs a scenario, and no model_params"):
        Page()
    with pytest.raises(TypeError, match="needs a scenario, and no model_params"):
        Page(scenario=Town(), model_params=people(value=3))
    with pytest.raises(TypeError, match="need a RunConfiguration"):
        Page(TownModel(), scenario=Town())
    with pytest.raises(ValueError, match="slider"):
        Page(TownModel(), model_params=people())
