import matplotlib.pyplot as plt
import networkx as nx
import solara
from matplotlib.figure import Figure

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

# A visualization element has two halves. connect gets the model, and returns a
# function that returns what to draw at each time. This runs next to the model, so
# it returns a copy of what the model still changes. draw only gets those copies,
# and displays them with solara.


class NetworkPlot:
    window = 1

    def connect(self, model):
        return model.network.copy

    def draw(self, history):
        g = history[-1]
        pos = nx.multipartite_layout(g, subset_key="level", align="horizontal")
        fig = Figure()
        ax = fig.subplots()
        node_sizes = [g.nodes[node]["size"] for node in g.nodes]
        node_colors = [g.nodes[node]["level"] for node in g.nodes()]

        nx.draw(
            g,
            pos,
            node_size=node_sizes,
            node_color=node_colors,
            cmap=plt.cm.coolwarm,
            with_labels=True,
            ax=ax,
        )
        ax.set_axis_off()

        solara.FigureMatplotlib(fig)


# Display it using the following command in the example directory:
# solara run app.py
# It will automatically update and display any changes made to this file
page = ThreadedViz(
    lambda **params: MultiLevelAllianceModel(scenario=AllianceScenario(**params)),
    [NetworkPlot()],
    model_params,
    name="Alliance Formation Model",
)
page  # noqa
