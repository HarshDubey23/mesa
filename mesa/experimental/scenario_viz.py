"""Look at any run of a sweep, after the sweep is done.

A store keeps the scenario of each run, with its parameters and its random stream.
That is enough to run it again, exactly as it was. So nothing has to be drawn or kept
for it during the sweep, and it also works for a run that failed: the page then shows
the model up to the error. ``End`` goes there at once, and ``Back`` shows what came
before it.

Example:
    >>> from mesa.examples import BoltzmannWealth
    >>> from mesa.examples.basic.boltzmann_wealth_model.model import BoltzmannScenario
    >>> from mesa.experimental.scenarios import DiskStore, RunConfiguration
    >>> from mesa.experimental.threaded_viz import LinePlot
    >>> page = ScenarioViz(  # doctest: +SKIP
    ...     DiskStore.from_directory("results", BoltzmannScenario),
    ...     RunConfiguration(BoltzmannWealth, until=100),
    ...     [LinePlot("gini")],
    ... )
"""

from __future__ import annotations

import collections

import pandas as pd
import pyarrow as pa
import solara

from mesa.experimental.scenarios import RunConfiguration, RunId, Store
from mesa.experimental.scenarios.exceptions import FailureOrigin, RunStageException
from mesa.experimental.scenarios.store import ID_COLUMNS, RunRecord, Status
from mesa.experimental.threaded_viz import Component, ThreadedViz


@solara.component
def ScenarioViz(
    store: Store,
    config: RunConfiguration,
    components: list[Component | tuple[Component, int]],
    *,
    play_interval: int = 100,
    steps_back: int = 100,
    name: str | None = None,
    render_interval: float | None = None,
):
    """Show a list of the runs in a store, and run the chosen one again.

    The run is only the same as in the sweep if the model is, and if looking at it
    doesn't change it. At the end, the page therefore compares it with the stored run. If
    they differ, it runs the model once more without the page, to say which of the two it
    is.

    Args:
        store: the store with the runs, from ``run_scenarios`` or
            ``DiskStore.from_directory``.
        config: how the runs were run, the same as for ``run_scenarios``. A model that
            writes to a file itself does that again here, so give it another file.
        components: what to show of a run, as for ``ThreadedViz``.
        play_interval: how long to wait after drawing an entry before showing the
            next, in milliseconds.
        steps_back: how many entries the page can go back.
        name: the title of the page.
        render_interval: the model time between two entries, as for ``ThreadedViz``.
    """
    # Failed runs first, they are the ones to look for in a large sweep
    runs = solara.use_memo(
        lambda: _label(
            store.failed() | store.aborted() | store.succeeded() | store.pending()
        ),
        [store],
    )
    shown, show = solara.use_state(None)
    # With its run, because a run can end after another one was chosen
    checked, set_checked = solara.use_state((None, ""))

    if name:
        with solara.AppBar():
            solara.AppBarTitle(name)
    # Unlike solara.Select, it can be searched
    solara.v.Autocomplete(
        label="Run (type to search, for example FAILED)",
        items=list(runs),
        v_model=shown,
        on_v_model=show,
    )
    if shown is None:
        return

    run_id, record = runs[shown]

    def make_model():
        set_checked((None, ""))  # what was compared before a reset
        return config.instantiate_model(record.scenario)

    def find_problem(outcomes):
        if record.status is Status.FAILED:
            return "It ends without the error."
        different = _find_differences(outcomes, store.retrieve_output(run_id))
        return different and f"Its outcomes are different: {', '.join(different)}."

    def compare(model):
        failure = record.failure
        if record.status not in (Status.SUCCEEDED, Status.FAILED) or (
            # The model did run to its end, only its outcomes couldn't be stored
            failure is not None and failure.origin is FailureOrigin.WRITING
        ):
            return
        problem = find_problem(config.extract_output(model))
        if problem:
            set_checked((shown, f"{problem} Running it without the page, to see why."))
            try:
                changed = find_problem(config(record.scenario))
            except RunStageException as error:
                # shortcut: a message with a memory address always differs, compare
                # the time of the error once a store keeps it
                changed = failure is None or str(error.__cause__) != failure.message
            problem += (
                " The model or its settings have changed."
                if changed
                else " Without the page it still repeats, so a component changes the "
                "model by reading it."
            )
        set_checked((shown, problem))

    if record.failure is not None:
        solara.Error(
            f"In the sweep: {record.failure.exception_type}: {record.failure.message}"
        )
    if checked[0] == shown:
        if checked[1]:
            solara.Warning(f"This is not the run of the sweep. {checked[1]}")
        else:
            solara.Success("The outcomes are the same as in the sweep.")
    ThreadedViz(
        make_model,
        components,
        play_interval=play_interval,
        steps_back=steps_back,
        run_model=config.run_model,
        on_end=compare,
        render_interval=render_interval,
    ).key(shown)


def _label(runs: dict[RunId, RunRecord]) -> dict[str, tuple[RunId, RunRecord]]:
    """Name each run by its ids, status, and the parameters that aren't always equal."""
    parameters = [
        {name: f"{name}={value}" for name, value in record.scenario}
        for record in runs.values()
    ]
    seen = collections.defaultdict(set)
    for texts in parameters:
        for name, text in texts.items():
            seen[name].add(text)
    return {
        ", ".join(
            [
                f"scenario {run_id.scenario_id}",
                f"replication {run_id.replication_id}",
                record.status.value,
                *(text for name, text in texts.items() if len(seen[name]) > 1),
            ]
        ): (run_id, record)
        for (run_id, record), texts in zip(runs.items(), parameters)
    }


def _find_differences(
    outcomes: dict[str, pd.DataFrame], stored: dict[str, pd.DataFrame]
) -> list[str]:
    """Return the names of the outcomes that aren't the same as the stored ones."""
    # A run on disk has every outcome of the sweep, without rows if it wasn't its own
    missing = {name for name in stored.keys() - outcomes if len(stored[name])}
    return sorted(
        missing
        | {
            name
            for name, frame in outcomes.items()
            if name not in stored or not _is_same(frame, stored[name])
        }
    )


def _is_same(frame: pd.DataFrame, stored: pd.DataFrame) -> bool:
    """Compare a frame with one from a store, which can have changed its types.

    On disk, all runs share one schema. So a whole number can have become a float, a
    tuple a list, and a column that only other runs have is empty.
    """
    stored = stored.drop(columns=[*ID_COLUMNS], errors="ignore")
    if not set(frame) <= set(stored) or stored.drop(columns=[*frame]).notna().any(
        axis=None
    ):
        return False
    stored = stored[[*frame]]
    schema = pa.Schema.from_pandas(stored, preserve_index=False)
    try:
        ours, theirs = (
            pa.Table.from_pandas(f, schema=schema, preserve_index=False).to_pandas()
            for f in (frame, stored)
        )
    except pa.ArrowException:  # a value that doesn't fit in the stored type
        return False
    return ours.equals(theirs)
