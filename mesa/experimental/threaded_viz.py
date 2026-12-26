"""Run a model on its own thread and show it in Solara through a small queue.

Pathfinding for https://github.com/mesa/mesa/discussions/4484.

The model thread is the only one that touches the model. Each time the model's time
is about to move on, it puts one entry in a bounded queue, with what each component
needs to draw the state at that time. Solara takes entries from the queue at its own
pace and draws them, so all components always show the same time, and none is drawn
while events at that time still have to run.

When the queue is full, the model waits. Pausing therefore only means that Solara
stops taking entries, and a single step means that it takes one. There is an entry at
the start and after each time unit, and one for each time in between at which something
happened. A model with many events can have thousands of those. With a
``render_interval`` there are fewer: one for each multiple of it, and one at the end.

Stepping back shows an entry that was shown before. The model doesn't go back with it.
Going forward again first shows the entries that were kept, and then takes new ones.

A parameter that is changed during a run takes effect after the entries that are
already in the queue. The model thread sets it at the next time, before the events at
that time, so they already use the new value. The model's own handlers of ``time`` run
before that and use it from the time after.

A model can make a copy of itself and run it, for example to compare two plans. The
copy isn't shown, and doesn't wait for Solara or get changed parameters.

The code of a ``CommandConsole`` also runs on the model thread, while the model waits.
It can read and change the model, but not schedule events or run the model. The model
only runs then while the page waits for the next entry, so the console and the page
are at the same time.

A component has two halves, so that it can work on both threads:

- ``connect(model)`` is called once on the model thread. It returns a function
  without arguments that is called for every entry and returns the component's
  part of it. This part may not refer to anything the model still changes.
  The function is called once all events at a time have run, not for each event.
  It can be called again for the same time, so it shouldn't count its own calls.
- ``draw(history)`` is called by Solara with the parts of the last ``window``
  entries up to the one that is shown, or of all of them if ``window`` is None. All
  parts of a run are then kept, so they should be small. It can get the same part
  again, so it shouldn't change it. All browser sessions draw with the same
  component, so it shouldn't keep a chart or a widget on ``self`` either.

Example:
    >>> from mesa.examples import BoltzmannWealth
    >>> from mesa.visualization.components import AgentPortrayalStyle
    >>> page = ThreadedViz(  # doctest: +SKIP
    ...     lambda: BoltzmannWealth(),
    ...     [SpaceView(lambda agent: AgentPortrayalStyle()), LinePlot("gini")],
    ... )
"""

from __future__ import annotations

import collections
import copy
import functools
import threading
import traceback
from collections.abc import Callable, Collection
from types import SimpleNamespace
from typing import Any, Protocol

import solara
from matplotlib.figure import Figure

from mesa.discrete_space import Network, VoronoiGrid
from mesa.experimental.data_collection import ModelState, RecordingPolicy
from mesa.experimental.data_collection.baserecorder import _concat_snapshots
from mesa.experimental.mesa_signals import ModelSignals, ObservableSignals
from mesa.model import Model
from mesa.visualization import CommandConsole, SpaceRenderer
from mesa.visualization.solara_viz import (
    ComponentsView,
    SpaceRendererComponent,
    UserInputs,
    split_model_params,
)
from mesa.visualization.space_drawers import NetworkSpaceDrawer

__all__ = ["Component", "LinePlot", "ModelRun", "SpaceView", "ThreadedViz"]


class Component(Protocol):
    """Something ``ThreadedViz`` can show, see the module's docstring."""

    window: int | None

    def connect(self, model: Model) -> Callable[[], Any]:
        """Return the function that takes this component's part of an entry."""

    def draw(self, history: list[Any]) -> None:
        """Draw the parts of the entries that were shown, oldest first."""


class LinePlot:
    """A line for each of the given model attributes, over time."""

    def __init__(
        self,
        *attributes: str,
        window: int | None = None,
        colors: list[str] | None = None,
        post_process: Callable | None = None,
    ):
        """Create the plot.

        Args:
            attributes: names of the model attributes to plot, which are numbers.
            window: how many of the last entries to show, or None for all.
            colors: a color for each attribute.
            post_process: called with the Matplotlib axes, or with the Altair chart,
                which it then has to return.
        """
        self.attributes = attributes
        self.window = window
        self.colors = colors or [None] * len(attributes)
        self.post_process = post_process

    def connect(self, model):
        """Take a snapshot of the attributes for each entry."""
        # Without a type, an attribute that is 0 first could not be 0.5 later
        schema = dict.fromkeys(self.attributes, float)
        state = ModelState("plot", model, list(self.attributes), schema=schema)
        return lambda: state.take_snapshot(model.time)

    def draw(self, history):
        """Draw the lines."""
        data = _concat_snapshots(history).to_pandas()
        ax = Figure().add_subplot()
        for name, color in zip(self.attributes, self.colors, strict=True):
            ax.plot(data["time"], data[name], label=name, color=color)
        ax.set_xlabel("time")
        ax.legend()
        if self.post_process is not None:
            self.post_process(ax)
        solara.FigureMatplotlib(ax.figure, format="png", bbox_inches="tight")


class _EntryRenderer(SpaceRenderer):
    """Draws what was stored for one entry, without reading the model.

    Has the settings of ``renderer``, and draws in the same way.
    """

    def __init__(self, space_drawer, agents, layers, renderer):
        self.__dict__.update(renderer.__dict__)
        self.space_drawer = space_drawer
        self.backend_renderer = type(renderer.backend_renderer)(space_drawer)
        self.backend_renderer.initialize_canvas()
        self._agents = agents
        self._layers = layers

    def _update_space_drawer(self):
        """Keep the drawer, because it was made for this entry."""

    def draw_agents(self):
        """Draw the stored agents."""
        return self.backend_renderer.draw_agents(
            dict(self._agents),  # a copy, because drawing removes keys from it
            **{**self._get_altair_chart_size(), **self.draw_agent_kwargs},
        )

    def draw_property_layer(self):
        """Draw the stored property layers."""
        return self.backend_renderer.draw_property_layer(
            self.space,  # only for its type and size, which don't change
            self._layers,
            self.property_layer_portrayal,
            **self._get_altair_chart_size(),
        )


class SpaceView:
    """The model's space, drawn in the same way as in ``SolaraViz``."""

    window = 1

    def __init__(
        self,
        agent_portrayal: Callable,
        property_layer_portrayal: Callable | None = None,
        *,
        space: str | None = None,
        backend: str = "matplotlib",
        structure: dict[str, Any] | None = None,
        post_process: Callable | None = None,
        **kwargs,
    ):
        """Create the view.

        Args:
            agent_portrayal: returns an AgentPortrayalStyle for an agent. It is
                called on the model thread.
            property_layer_portrayal: returns a PropertyLayerStyle for the name of a
                property layer. Without it, the layers are not shown.
            space: the name of the space to draw, as in ``SpaceRenderer``.
            backend: "matplotlib" or "altair".
            structure: the arguments for ``SpaceRenderer.setup_structure``.
            post_process: called with the Matplotlib axes, or with the Altair chart,
                which it then has to return.
            **kwargs: the other arguments for ``SpaceRenderer.setup_agents``.
        """
        self.agent_portrayal = agent_portrayal
        self.property_layer_portrayal = property_layer_portrayal
        self.space = space
        self.backend = backend
        self.structure = structure or {}
        self.post_process = post_process
        self.kwargs = kwargs

    def connect(self, model):
        """Collect the agents and property layers for each entry."""
        renderer = (
            SpaceRenderer(model, backend=self.backend, space=self.space)
            .setup_structure(**self.structure)
            .setup_agents(self.agent_portrayal, **self.kwargs)
            .setup_property_layer(self.property_layer_portrayal)
        )
        renderer.post_process = self.post_process
        if "viz_dims" in self.structure:
            renderer.space_drawer.set_viz_dims(self.structure["viz_dims"])
        space = renderer.space
        seen = shared = None

        def take():
            nonlocal seen, shared
            agents = renderer.backend_renderer.collect_agent_data(
                space,
                self.agent_portrayal,
                default_size=renderer.space_drawer.s_default,
            )
            layers = None
            if self.property_layer_portrayal is not None:
                layers = {
                    name: layer.copy() for name, layer in space.property_layers.items()
                }
            drawer = renderer.space_drawer
            if isinstance(space, Network):
                # The model can change the graph, so draw a copy, shared until it does
                current = [*space.all_cells.cells, *space.G.edges]
                if current != seen:
                    seen = current
                    shared = NetworkSpaceDrawer(space)
                    shared.graph = shared.graph.copy()
                drawer = shared
            elif isinstance(space, VoronoiGrid):
                # The model can remove cells, so draw a copy, shared until it does
                current = list(space.all_cells.cells)
                if current != seen:
                    seen = current
                    shared = copy.copy(renderer.space_drawer)
                    edges = shared._get_unique_segments()
                    shared._get_unique_segments = lambda edges=edges: edges
                drawer = shared
            return drawer, renderer._map_coordinates(agents), layers, renderer

        return take

    def draw(self, history):
        """Draw the space of the last entry."""
        renderer = _EntryRenderer(*history[-1])
        # The renderer is new for each entry, so the figure is drawn again
        SpaceRendererComponent(
            SimpleNamespace(**{self.space or "grid": renderer.space}),
            renderer,
            dependencies=[renderer],
        )


class ModelRun:
    """A model on its own thread, and the queue between it and the display.

    Attributes:
        error: the exception that ended the run, if any.
    """

    def __init__(
        self,
        make_model: Callable[[], Model],
        components: list[Component],
        queue_size: int = 4,
        steps_back: int = 100,
        run_model: Callable[[Model], Any] | None = None,
        on_end: Callable[[Model], Any] | None = None,
        render_interval: float | None = None,
    ):
        """Prepare a run. Nothing happens until ``start``.

        Args:
            make_model: creates the model. It is called on the model thread.
            components: the components that need data from the model.
            queue_size: how many entries the model can be ahead of the display. With
                0, the model only runs while the display waits for an entry.
            steps_back: how many entries before the last one are kept.
            run_model: runs the model until the end. By default the model runs until
                it stops itself.
            on_end: called on the model thread once ``run_model`` is done, but not
                after an error or if the run was closed before that.
            render_interval: the model time between two entries, or None for an entry
                at each time.
        """
        if queue_size < 0:
            raise ValueError(f"queue_size can't be negative, got {queue_size}")
        if steps_back < 0:
            raise ValueError(f"steps_back can't be negative, got {steps_back}")
        self.error: Exception | None = None
        self._make_model = make_model
        self._components = components
        self._queue_size = queue_size
        self._run_model = run_model or _run_until_stopped
        self._on_end = on_end
        self._policy = None
        if render_interval is not None:
            self._policy = RecordingPolicy(render_interval, repeat_unchanged=False)
        self._times: collections.deque[float] = collections.deque(maxlen=steps_back + 1)
        self._history = [
            collections.deque(maxlen=c.window and c.window + steps_back)
            for c in components
        ]
        self._back = 0  # how far the entry that is shown is behind the last one
        # Not a queue.Queue, because closing one while a thread waits for it
        # needs Python 3.13. The condition guards everything below.
        self._changed = threading.Condition()
        self._queue: collections.deque[tuple[float, list[Any]]] = collections.deque()
        self._wanted = False  # whether the display asked for an entry there wasn't yet
        self._version = 0
        self._new_values: dict[str, Any] = {}
        self._calls: collections.deque[tuple[Callable, Callable]] = collections.deque()
        self._closed = False
        self._ended = False

    def start(self) -> Callable[[], None]:
        """Start the model thread and return the function that ends it."""
        threading.Thread(target=self._run, name="mesa-model", daemon=True).start()
        return self.close

    def close(self) -> None:
        """Stop the model before its time moves on, which ends its thread."""
        with self._changed:
            self._closed = True
            self._queue.clear()
            self._changed.notify_all()

    def set_parameter(self, name: str, value: Any) -> None:
        """Set an attribute of the model, after the entries already in the queue."""
        with self._changed:
            self._new_values[name] = value

    def call(self, function: Callable[[Model], Any], done: Callable[[], Any]) -> None:
        """Call ``function`` with the model, on the model thread while the model waits.

        Args:
            function: can read and change the model, but not schedule events. It
                shouldn't raise, because that ends the run.
            done: called after that, when the entry has what ``function`` changed.
        """
        with self._changed:
            self._calls.append((function, done))
            self._changed.notify_all()

    def _run(self) -> None:
        model = None
        takes = []

        def get_parts():
            return [take() for take in takes]

        try:
            model = self._make_model()
            takes += [component.connect(model) for component in self._components]

            def put_entry(signal):
                # A copy of the model has these handlers too, and isn't shown
                if signal.owner is not model:
                    return
                new_time = signal.additional_kwargs["new_time"]
                if self._policy is None or self._policy.find_due_times(
                    None, model.time, new_time
                ):
                    self._put(model.time, get_parts())
                    self._wait(self._has_room, model, get_parts)
                if self._closed:
                    model.stop()

            # The model waits in here when the queue is full. Everything at the
            # current time has run and time hasn't moved yet, so its state is complete.
            model.observe("model", ModelSignals.TIME_ADVANCING, put_entry)

            def set_new_values(signal):
                if signal.owner is not model:
                    return
                with self._changed:
                    new_values, self._new_values = self._new_values, {}
                for name, value in new_values.items():
                    if not hasattr(model, name):
                        raise AttributeError(
                            f"{name!r} can't change during a run, because "
                            f"{type(model).__name__} has no attribute with that name"
                        )
                    setattr(model, name, value)

            # Time has just moved on and no event has run yet at the new time. A
            # handler of TIME_ADVANCING would be too early: others may still have to
            # record the state at the old time.
            model.observe("time", ObservableSignals.CHANGED, set_new_values)
            self._run_model(model)
            if self._on_end is not None and not self._closed:
                self._on_end(model)
            self._put(model.time, get_parts())  # time doesn't move on from here
        except Exception as error:
            # A run_model with a loop of its own can't go on with a stopped model
            if not self._closed:
                traceback.print_exception(error)
                self.error = error
        finally:
            with self._changed:
                self._ended = True
                self._changed.notify_all()
        # The console still works after the run. After an error, a component may fail
        # to read the model.
        self._wait(lambda: False, model, None if self.error else get_parts)

    def _put(self, time: float, parts: list[Any]) -> None:
        with self._changed:
            if not self._closed:
                self._queue.append((time, parts))
                self._changed.notify_all()

    def _has_room(self) -> bool:
        return len(self._queue) < max(self._queue_size, self._wanted)

    def _wait(
        self,
        ready: Callable[[], bool],
        model: Model | None,
        get_parts: Callable[[], list[Any]] | None = None,
    ) -> None:
        """Wait on the model thread until ``ready`` or closed, and do what is asked."""
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._closed or self._calls or ready())
                if self._closed or not self._calls:
                    return
                function, done = self._calls.popleft()
            function(model)
            if get_parts is not None:
                self._replace_last(get_parts())
            done()

    def _replace_last(self, parts: list[Any]) -> None:
        """Replace the newest entry, in the queue or already shown."""
        with self._changed:
            if self._queue:
                self._queue[-1] = (self._queue[-1][0], parts)
                return
            for history, part in zip(self._history, parts):
                history[-1] = part
            self._version += 1

    def take(self, wait: bool = False) -> bool:
        """Show the next entry, from the queue unless a later one was shown before.

        Args:
            wait: wait for the model if the queue is empty.

        Returns:
            Whether there was an entry.
        """
        with self._changed:
            if self._back:
                self._back -= 1
                self._version += 1
                return True
            if not self._queue:
                self._wanted = True
                self._changed.notify_all()
            if wait:
                self._changed.wait_for(
                    lambda: self._queue or self._ended or self._closed
                )
            if not self._queue:
                return False
            self._wanted = False
            self._version += 1
            time, parts = self._queue.popleft()
            # A handler of TIME_ADVANCING can stop the model, and then there are two
            # entries for the last time. The page can have stepped back during the wait.
            replace = bool(self._times) and time == self._times[-1]
            for history, part in zip([self._times, *self._history], [time, *parts]):
                if replace:
                    history.pop()
                history.append(part)
            self._changed.notify_all()
            return True

    def step_back(self) -> None:
        """Show the entry before the one that is shown, if there is one."""
        with self._changed:
            if self.can_step_back:
                self._back += 1
                self._version += 1

    @property
    def can_step_back(self) -> bool:
        """Whether an entry before the one that is shown was kept."""
        with self._changed:
            return self._back + 1 < len(self._times)

    @property
    def time(self) -> float | None:
        """The model time of the entry that is shown, or None before the first."""
        with self._changed:
            return self._times[-1 - self._back] if self._times else None

    @property
    def version(self) -> int:
        """A number that changes each time there is something else to draw."""
        with self._changed:
            return self._version

    def get_history(self) -> list[list[Any]]:
        """Return the parts to draw for each component, all up to the same entry."""
        with self._changed:
            shown = []
            for component, history in zip(self._components, self._history):
                parts = list(history)[: len(history) - self._back]
                shown.append(parts[-component.window :] if component.window else parts)
            return shown

    @property
    def finished(self) -> bool:
        """Whether the model has ended and its last entry is shown."""
        with self._changed:
            return self._ended and not self._queue and not self._back


def _run_until_stopped(model: Model) -> None:
    while not model.stopped:
        model.run_for(1)


@solara.component
def _Entries(run: ModelRun, components: list[tuple[Component, int]], version: int):
    """Draw what was shown so far, or empty cards before the first entry.

    Separate from the controls, because Solara only draws a component again when an
    argument changes. ``version`` changes with every entry, a click on a button
    doesn't change it.
    """
    history = solara.use_ref(None)
    # Once, so all cards show the same entry
    history.current = None if run.time is None else run.get_history()

    def make_card(i, component):
        @solara.component
        def Card(entry):
            # With a height, an image is made to fit in its card
            with solara.Column(style="height: 100%"):
                if history.current is not None:
                    component.draw(history.current[i])

        return Card

    cards = solara.use_memo(
        lambda: [(make_card(i, c), page) for i, (c, page) in enumerate(components)], []
    )
    # It gives its second argument to every card. For SolaraViz that is the model.
    ComponentsView(list(cards), (run, version))


@solara.component
def ThreadedViz(
    make_model: Callable[..., Model],
    components: list[Component | tuple[Component, int]],
    model_params: dict[str, Any] | None = None,
    *,
    live_params: Collection[str] = (),
    play_interval: int = 100,
    queue_size: int | None = None,
    steps_back: int = 100,
    name: str | None = None,
    run_model: Callable[[Model], Any] | None = None,
    on_end: Callable[[Model], Any] | None = None,
    render_interval: float | None = None,
):
    """Show a model that runs on its own thread.

    Args:
        make_model: creates the model, at the start and on every reset. Each
            browser session gets its own model. It is called with the current value
            of each of the ``model_params``. After a reset the old model still
            finishes the step it is in, so more than one model can run at the same
            time. They shouldn't write to the same file.
        components: what to show, each in a card that can be moved and resized. Give
            ``(component, page)`` to put it on another page than 0. A
            ``CommandConsole`` is shown in the sidebar.
        model_params: parameters of the model, in the same form as for ``SolaraViz``.
            A changed value is used from the next reset.
        live_params: names of the inputs in ``model_params`` that also change the
            running model. Each has to be an attribute of the model that can be set.
        play_interval: how long to wait after drawing an entry before showing the
            next, in milliseconds.
        queue_size: how many entries the model can be ahead of the display. The
            default is 4, or 0 with a ``CommandConsole``, so that the console sees the
            model at the time that is shown.
        steps_back: how many entries the page can go back. Each one is kept in memory,
            for ``SpaceView`` about 90 KB for 1,000 agents.
        name: the title of the page.
        run_model: runs the model until the end, for example with ``model.run_until``.
            By default the model runs until it stops itself. With this, the page also
            has a button to go to the end without drawing each entry before it.
        on_end: called with the model once ``run_model`` is done, on the model thread.
            Not after an error or a reset.
        render_interval: the model time between two entries. By default each time at
            which something happened is shown, which is slow for a model with many
            events. After an error, the last entry can be up to this much older.
    """
    has_console = CommandConsole in components
    if queue_size is None:
        queue_size = 0 if has_console else 4
    paged = [
        component if isinstance(component, tuple) else (component, 0)
        for component in components
        if component is not CommandConsole
    ]
    inputs, fixed = split_model_params(model_params or {})
    if unknown := set(live_params) - set(inputs):
        raise ValueError(f"live_params without an input: {sorted(unknown)}")
    values, set_values = solara.use_state(
        {**fixed, **{name: options.get("value") for name, options in inputs.items()}}
    )
    resets, set_resets = solara.use_state(0)
    playing = solara.use_reactive(False)
    to_end = solara.use_ref(False)  # whether playing skips the drawing
    _, redraw = solara.use_state(0)

    run = solara.use_memo(
        lambda: ModelRun(
            functools.partial(make_model, **values),
            [component for component, _ in paged],
            queue_size,
            steps_back,
            run_model,
            on_end,
            render_interval,
        ),
        [resets],
    )
    solara.use_effect(run.start, [run])
    drawn = solara.use_memo(threading.Event, [])
    solara.use_effect(drawn.set)  # after every render

    def show_next(wait=False):
        run.take(wait)
        redraw(lambda count: count + 1)

    def step():
        # In a thread, because waiting for the model here would block the whole page,
        # also for Reset
        threading.Thread(target=show_next, args=(True,), daemon=True).start()

    def show_previous():
        run.step_back()
        redraw(lambda count: count + 1)

    def play(cancel: threading.Event):
        if run.time is None:
            show_next(wait=True)
        while playing.value and not cancel.wait(
            0 if to_end.current else play_interval / 1000
        ):
            if run.finished:
                playing.value = False
                break
            if to_end.current:
                run.take(wait=True)
                continue
            # Solara keeps drawing for as long as there is something new, and a click
            # waits for that. So only take the next entry once this one is drawn.
            drawn.clear()
            show_next(wait=queue_size == 0)
            drawn.wait(timeout=5)

    # Starts only after the previous one has returned, so there is never more than
    # one, also after pausing and playing quickly.
    solara.use_thread(play, dependencies=[run, playing.value], intrusive_cancel=False)

    def change(name, value):
        set_values(lambda values: {**values, name: value})
        if name in live_params:
            run.set_parameter(name, value)

    def toggle_playing(until_end=False):
        to_end.current = until_end
        playing.value = not playing.value

    def reset():
        playing.value = False
        set_resets(resets + 1)

    if name:
        with solara.AppBar():
            solara.AppBarTitle(name)

    if inputs or has_console:
        with solara.Sidebar(), solara.Column():
            if inputs:
                with solara.Card("Model Parameters"):
                    UserInputs(inputs, on_change=change)
            if has_console:
                with solara.Card("Command Console"):
                    CommandConsole(
                        call=lambda function: run.call(
                            function, lambda: redraw(lambda count: count + 1)
                        )
                    )

    finished = run.finished
    with solara.Row():
        solara.Button("Reset", color="primary", on_click=reset)
        solara.Button(
            "Back",
            color="primary",
            on_click=show_previous,
            disabled=playing.value or not run.can_step_back,
        )
        solara.Button(
            "❚❚" if playing.value else "▶",
            color="primary",
            on_click=toggle_playing,
            disabled=finished,
        )
        solara.Button(
            "Step",
            color="primary",
            on_click=step,
            disabled=playing.value or finished,
        )
        if run_model is not None:
            solara.Button(
                "End",
                color="primary",
                on_click=lambda: toggle_playing(until_end=True),
                disabled=playing.value or finished,
            )
        if run.time is not None:
            solara.Text(f"Time: {run.time:g}")

    if finished and run.error is not None:
        solara.Error(f"error in model: {run.error}")

    _Entries(run, paged, run.version)
