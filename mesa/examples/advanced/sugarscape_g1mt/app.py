from mesa.examples.advanced.sugarscape_g1mt.model import (
    SugarscapeG1mt,
    SugarScapeScenario,
)
from mesa.experimental.threaded_viz import LinePlot, SpaceView, ThreadedViz
from mesa.visualization import Slider
from mesa.visualization.components import AgentPortrayalStyle, PropertyLayerStyle


def agent_portrayal(agent):
    return AgentPortrayalStyle(
        x=agent.cell.coordinate[0],
        y=agent.cell.coordinate[1],
        color="black",
        marker="o",
        size=10,
        zorder=1,
    )


def property_layer_portrayal(layer):
    if layer == "sugar":
        return PropertyLayerStyle(
            color="blue", alpha=0.8, colorbar=True, vmin=0, vmax=4
        )
    return PropertyLayerStyle(color="red", alpha=0.8, colorbar=True, vmin=0, vmax=4)


def post_process(chart):
    chart = chart.properties(width=400, height=400)
    return chart


model_params = {
    "rng": {
        "type": "InputText",
        "value": 42,
        "label": "Random Seed",
    },
    # Population parameters
    "initial_population": Slider(
        "Initial Population", value=200, min=50, max=500, step=10
    ),
    # Agent endowment parameters
    "endowment_min": Slider("Min Initial Endowment", value=25, min=5, max=30, step=1),
    "endowment_max": Slider("Max Initial Endowment", value=50, min=30, max=100, step=1),
    # Metabolism parameters
    "metabolism_min": Slider("Min Metabolism", value=1, min=1, max=3, step=1),
    "metabolism_max": Slider("Max Metabolism", value=5, min=3, max=8, step=1),
    # Vision parameters
    "vision_min": Slider("Min Vision", value=1, min=1, max=3, step=1),
    "vision_max": Slider("Max Vision", value=5, min=3, max=8, step=1),
    # Trade parameter
    "enable_trade": {"type": "Checkbox", "value": True, "label": "Enable Trading"},
}

# Here, the space uses the Altair backend, while the plots use Matplotlib.
# Both can be mixed and matched to enhance the visuals of your model.
page = ThreadedViz(
    lambda **params: SugarscapeG1mt(scenario=SugarScapeScenario(**params)),
    [
        SpaceView(
            agent_portrayal,
            property_layer_portrayal,
            backend="altair",
            post_process=post_process,
        ),
        (LinePlot("n_traders"), 1),
        (LinePlot("price"), 1),
    ],
    model_params,
    play_interval=150,
    name="Sugarscape {G1, M, T}",
)
page  # noqa
