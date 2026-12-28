from mesa.examples.basic.boltzmann_wealth_model.model import (
    BoltzmannScenario,
    BoltzmannWealth,
)
from mesa.experimental.threaded_viz import LinePlot, SpaceView, ThreadedViz
from mesa.mesa_logging import INFO, log_to_stderr
from mesa.visualization.components import AgentPortrayalStyle

log_to_stderr(INFO)


def agent_portrayal(agent):
    return AgentPortrayalStyle(
        color=agent.wealth,
        tooltip={"Agent ID": agent.unique_id, "Wealth": agent.wealth},
    )  # we are using a colormap to translate wealth to color


model_params = {
    "rng": {
        "type": "InputText",
        "value": 42,
        "label": "Random Seed",
    },
    "n": {
        "type": "SliderInt",
        "value": 50,
        "label": "Number of agents:",
        "min": 10,
        "max": 100,
        "step": 1,
    },
    "width": 10,
    "height": 10,
}


# To run the visualization, save this code as app.py and run `solara run app.py`
page = ThreadedViz(
    lambda **params: BoltzmannWealth(scenario=BoltzmannScenario(**params)),
    [
        SpaceView(
            agent_portrayal,
            backend="altair",
            # To customize the grid appearance.
            structure={"color": "black", "linestyle": "--", "alpha": 0.3},
            # Color by wealth, with a colorbar to read it from.
            cmap="viridis",
            vmin=0,
            vmax=10,
            colorbar=True,
            colorbar_label="Wealth",
        ),
        LinePlot("gini"),
    ],
    model_params,
    name="Boltzmann Wealth Model",
)
page  # noqa
