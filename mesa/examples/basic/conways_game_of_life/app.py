from mesa.examples.basic.conways_game_of_life.model import ConwaysGameOfLife
from mesa.experimental.threaded_viz import SpaceView, ThreadedViz
from mesa.visualization.components import AgentPortrayalStyle


def agent_portrayal(agent):
    return AgentPortrayalStyle(
        color="white" if agent.state == 0 else "black",
        marker="s",
        size=30,
    )


def post_process(ax):
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


model_params = {
    "rng": {
        "type": "InputText",
        "value": 42,
        "label": "Random Seed",
    },
    "width": {
        "type": "SliderInt",
        "value": 50,
        "label": "Width",
        "min": 5,
        "max": 60,
        "step": 1,
    },
    "height": {
        "type": "SliderInt",
        "value": 50,
        "label": "Height",
        "min": 5,
        "max": 60,
        "step": 1,
    },
    "initial_fraction_alive": {
        "type": "SliderFloat",
        "value": 0.2,
        "label": "Cells initially alive",
        "min": 0,
        "max": 1,
        "step": 0.01,
    },
}

# Display it using the following command in the example directory:
# solara run app.py
# It will automatically update and display any changes made to this file
page = ThreadedViz(
    ConwaysGameOfLife,
    [SpaceView(agent_portrayal, post_process=post_process)],
    model_params,
    name="Game of Life",
)
page  # noqa
