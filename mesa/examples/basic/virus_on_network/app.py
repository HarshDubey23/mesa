import math

import solara

from mesa.examples.basic.virus_on_network.model import State, VirusOnNetwork
from mesa.experimental.threaded_viz import LinePlot, SpaceView, ThreadedViz
from mesa.visualization import Slider
from mesa.visualization.components import AgentPortrayalStyle


def agent_portrayal(agent):
    node_color_dict = {
        State.INFECTED: "red",
        State.SUSCEPTIBLE: "green",
        State.RESISTANT: "gray",
    }
    return AgentPortrayalStyle(color=node_color_dict[agent.state], size=20)


class ResistantSusceptibleRatio:
    window = 1

    def connect(self, model):
        return lambda: (model.resistant_susceptible_ratio, model.infected)

    def draw(self, history):
        ratio, infected = history[-1]
        ratio_text = r"$\infty$" if ratio is math.inf else f"{ratio:.2f}"
        solara.Markdown(
            f"Resistant/Susceptible Ratio: {ratio_text}<br>Infected Remaining: {infected}"
        )


model_params = {
    "rng": {
        "type": "InputText",
        "value": 42,
        "label": "Random Seed",
    },
    "num_nodes": Slider(
        label="Number of agents",
        value=10,
        min=10,
        max=100,
        step=1,
    ),
    "avg_node_degree": Slider(
        label="Avg Node Degree",
        value=3,
        min=3,
        max=8,
        step=1,
    ),
    "initial_outbreak_size": Slider(
        label="Initial Outbreak Size",
        value=1,
        min=1,
        max=10,
        step=1,
    ),
    "virus_spread_chance": Slider(
        label="Virus Spread Chance",
        value=0.4,
        min=0.0,
        max=1.0,
        step=0.1,
    ),
    "virus_check_frequency": Slider(
        label="Virus Check Frequency",
        value=0.4,
        min=0.0,
        max=1.0,
        step=0.1,
    ),
    "recovery_chance": Slider(
        label="Recovery Chance",
        value=0.3,
        min=0.0,
        max=1.0,
        step=0.1,
    ),
    "gain_resistance_chance": Slider(
        label="Gain Resistance Chance",
        value=0.5,
        min=0.0,
        max=1.0,
        step=0.1,
    ),
}


page = ThreadedViz(
    VirusOnNetwork,
    [
        SpaceView(
            agent_portrayal,
            backend="altair",
            # Do this to customize the underlying network
            structure={
                "node_kwargs": {"color": "black", "filled": False, "strokeWidth": 5},
                "edge_kwargs": {"strokeDash": [6, 1]},
            },
        ),
        LinePlot(
            "infected",
            "susceptible",
            "resistant",
            colors=["red", "green", "gray"],
        ),
        ResistantSusceptibleRatio(),
    ],
    model_params,
    name="Virus Model",
)
page  # noqa
