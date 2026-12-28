import altair as alt
import pandas as pd
import solara

from mesa.examples.advanced.alliance_formation.model import (
    AllianceScenario,
    MultiLevelAllianceModel,
)
from mesa.experimental.threaded_viz import ThreadedViz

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
    "std_dev": {
        "type": "SliderFloat",
        "value": 0.1,
        "label": "Attribute variation:",
        "min": 0.01,
        "max": 0.4,
        "step": 0.01,
    },
}

# A visualization element has two halves. connect gets the model, and returns a function
# that returns what to draw at each time. This runs next to the model, so it may not
# return something that the model still changes. draw gets what was returned for the
# time that is shown, and displays it with solara.


def get_network(model):
    """Return the place and look of the agents, and the lines between them."""
    # Draw each level in rows of at most 15 agents, with the lowest level at the bottom
    agents_per_row = 15
    nodes = []
    y = 0
    for level, agents in sorted(model.agents.groupby("level")):
        for i, agent in enumerate(agents):
            row, column = divmod(i, agents_per_row)
            row_length = min(agents_per_row, len(agents) - row * agents_per_row)
            nodes.append(
                {
                    "id": agent.unique_id,
                    "x": column - (row_length - 1) / 2,
                    "y": y + row,
                    "level": level,
                    "size": model.network.nodes[agent.unique_id]["size"],
                    "power": round(agent.power, 3),
                    "position": round(agent.position, 3),
                }
            )
        y = nodes[-1]["y"] + 2

    nodes = pd.DataFrame(nodes)
    locations = nodes.set_index("id")[["x", "y"]]
    edges = pd.DataFrame(
        [
            [*locations.loc[source], *locations.loc[target]]
            for source, target in model.network.edges
        ],
        columns=["x", "y", "x2", "y2"],
    )
    return nodes, edges


def draw_network(nodes, edges):
    """Draw what get_network returned."""
    x = alt.X("x:Q", axis=None, scale=alt.Scale(padding=20))
    y = alt.Y("y:Q", axis=None, scale=alt.Scale(padding=20))
    edges_chart = (
        alt.Chart(edges)
        .mark_rule(color="gray", opacity=0.5)
        .encode(x=x, y=y, x2="x2:Q", y2="y2:Q")
    )
    nodes_chart = (
        alt.Chart(nodes)
        .mark_circle(opacity=1)
        .encode(
            x=x,
            y=y,
            # A categorical scheme, so a level keeps its color during the run
            color=alt.Color("level:N", scale=alt.Scale(scheme="set2"), title="Level"),
            size=alt.Size("size:Q", scale=alt.Scale(range=[250, 600]), legend=None),
            tooltip=["id:N", "level:N", "power:Q", "position:Q"],
        )
    )
    labels_chart = alt.Chart(nodes).mark_text(fontSize=10).encode(x=x, y=y, text="id:N")

    chart = (
        alt.layer(edges_chart, nodes_chart, labels_chart)
        .properties(width=460, height=360)
        .configure_view(strokeWidth=0)
        .interactive()
    )
    solara.FigureAltair(chart)


class NetworkPlot:
    """The network of agents and alliances."""

    window = 1

    def connect(self, model):
        return lambda: get_network(model)

    def draw(self, history):
        draw_network(*history[-1])


# Create the page. Display it using the following command in the example directory:
# solara run app.py
# It will automatically update and display any changes made to this file
page = ThreadedViz(
    lambda **params: MultiLevelAllianceModel(scenario=AllianceScenario(**params)),
    [NetworkPlot()],
    model_params,
    name="Alliance Formation Model",
)
page  # noqa
