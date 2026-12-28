from mesa.examples.advanced.wolf_sheep.agents import Animal, GrassPatch, Sheep, Wolf
from mesa.examples.advanced.wolf_sheep.model import WolfSheep, WolfSheepScenario
from mesa.experimental.threaded_viz import LinePlot, SpaceView, ThreadedViz
from mesa.visualization import Slider
from mesa.visualization.components import AgentPortrayalStyle


def wolf_sheep_portrayal(agent):
    if agent is None:
        return

    portrayal = AgentPortrayalStyle(
        size=50,
        marker="o",
        zorder=2,
    )

    if isinstance(agent, Wolf):
        portrayal.update(("color", "red"))
    elif isinstance(agent, Sheep):
        portrayal.update(("color", "cyan"))
    elif isinstance(agent, GrassPatch):
        if agent.fully_grown:
            portrayal.update(("color", "tab:green"))
        else:
            portrayal.update(("color", "tab:brown"))
        portrayal.update(("marker", "s"), ("size", 125), ("zorder", 1))

    if isinstance(agent, Animal):
        # Draw animals at their exact position in the meadow, not in the middle of
        # their grid cell. On the plot, cell (0, 0) goes from -0.5 to 0.5.
        grid = agent.model.grid
        x, y = (agent.position - grid.origin) / grid.cell_size - 0.5
        portrayal.update(("x", x), ("y", y))

    return portrayal


model_params = {
    "rng": {
        "type": "InputText",
        "value": 42,
        "label": "Random Seed",
    },
    "grass": {
        "type": "Select",
        "value": True,
        "values": [True, False],
        "label": "grass regrowth enabled?",
    },
    "grass_regrowth_time": Slider("Grass Regrowth Time", 30, 1, 50),
    "initial_sheep": Slider("Initial Sheep Population", 100, 10, 300),
    "sheep_reproduce": Slider("Sheep Reproduction Rate", 0.04, 0.01, 1.0, 0.01),
    "initial_wolves": Slider("Initial Wolf Population", 50, 5, 100),
    "wolf_reproduce": Slider(
        "Wolf Reproduction Rate",
        0.05,
        0.01,
        1.0,
        0.01,
    ),
    "wolf_gain_from_food": Slider("Wolf Gain From Food Rate", 20, 1, 50),
    "sheep_gain_from_food": Slider("Sheep Gain From Food", 4, 1, 10),
}


def post_process_space(ax):
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def post_process_lines(ax):
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.9))


page = ThreadedViz(
    lambda **params: WolfSheep(scenario=WolfSheepScenario(**params)),
    [
        SpaceView(wolf_sheep_portrayal, post_process=post_process_space),
        LinePlot(
            "n_wolves",
            "n_sheep",
            "n_grass",
            colors=["tab:orange", "tab:cyan", "tab:green"],
            post_process=post_process_lines,
        ),
    ],
    model_params,
    name="Wolf Sheep",
)
page  # noqa
