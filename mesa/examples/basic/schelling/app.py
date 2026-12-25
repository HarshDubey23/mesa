import os

import solara

from mesa.examples.basic.schelling.model import Schelling, SchellingScenario
from mesa.experimental.threaded_viz import LinePlot, SpaceView, ThreadedViz
from mesa.visualization import Slider
from mesa.visualization.components import AgentPortrayalStyle


class HappyAgents:
    """Display a text count of how many happy agents there are."""

    window = 1

    def connect(self, model):
        return lambda: model.happy

    def draw(self, history):
        solara.Markdown(f"**Happy agents: {history[-1]}**")


path = os.path.dirname(os.path.abspath(__file__))


def agent_portrayal(agent):
    style = AgentPortrayalStyle(
        x=agent.cell.coordinate[0],
        y=agent.cell.coordinate[1],
        marker=os.path.join(path, "resources", "orange_happy.png"),
        size=75,
    )
    if agent.type == 0:
        if agent.happy:
            style.update(
                (
                    "marker",
                    os.path.join(path, "resources", "blue_happy.png"),
                ),
            )
        else:
            style.update(
                (
                    "marker",
                    os.path.join(path, "resources", "blue_unhappy.png"),
                ),
                ("size", 50),
                ("zorder", 2),
            )
    else:
        if not agent.happy:
            style.update(
                (
                    "marker",
                    os.path.join(path, "resources", "orange_unhappy.png"),
                ),
                ("size", 50),
                ("zorder", 2),
            )

    return style


model_params = {
    "rng": {
        "type": "InputText",
        "value": 42,
        "label": "Random Seed",
    },
    "density": Slider("Agent density", 0.8, 0.1, 1.0, 0.1),
    "minority_pc": Slider("Fraction minority", 0.2, 0.0, 1.0, 0.05),
    "homophily": Slider("Homophily", 0.4, 0.0, 1.0, 0.05),
    "width": 20,
    "height": 20,
}

# Note: Models with images as markers are very performance intensive.
page = ThreadedViz(
    lambda **params: Schelling(scenario=SchellingScenario(**params)),
    [
        SpaceView(agent_portrayal),
        LinePlot("happy", colors=["tab:green"]),
        HappyAgents(),
    ],
    model_params,
)
page  # noqa
