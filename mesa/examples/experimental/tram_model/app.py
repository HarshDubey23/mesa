import solara
from matplotlib.figure import Figure

from mesa.examples.experimental.tram_model.model import TramScenario, TransitSystem
from mesa.examples.experimental.tram_model.utils import (
    POSITION_COLOR,
    SCALE,
    SPEED_COLOR,
    TITLE_SIZE,
    draw_track_view,
    tram_portrayal,
)
from mesa.experimental.threaded_viz import LinePlot, ThreadedViz
from mesa.visualization import Slider

model_params = {
    "rng": {
        "type": "InputText",
        "value": 42,
        "label": "Random Seed",
    },
    "n_stations": Slider("Number of stations", 20, 2, 40, 1),
    "station_spacing": Slider("Station spacing (m)", 200, 100, 1000, 50),
    "cruise_speed": Slider("Cruise speed (m/s)", 15, 5, 30, 1),
    "acceleration_rate": Slider("Acceleration (m/s^2)", 2.0, 0.5, 5.0, 0.5),
    "deceleration_rate": Slider("Deceleration (m/s^2)", 3.0, 0.5, 5.0, 0.5),
    "dwell_time": Slider("Dwell time (s)", 5, 0, 30, 1),
}


class TrackPlot:
    """Draw the route as a line of stations with the tram at its current position."""

    window = 1

    def connect(self, model):
        return lambda: (
            model.time,
            model.route,
            model.speed,
            tram_portrayal(model.tram),
        )

    def draw(self, history):
        time, route, speed, style = history[-1]
        fig = Figure(figsize=(7 * SCALE, 2.1 * SCALE))
        ax = fig.subplots()

        draw_track_view(ax, route, speed, style)
        ax.set_title(
            f"t={time:.1f}s   |   {style['position']:.1f} m   |   "
            f"{speed:.1f} m/s   |   {style['phase']}",
            color=style["color"],
            fontsize=TITLE_SIZE,
        )
        fig.tight_layout()

        solara.FigureMatplotlib(fig)


page = ThreadedViz(
    lambda **params: TransitSystem(scenario=TramScenario(**params)),
    [
        LinePlot("speed", colors=[SPEED_COLOR]),
        LinePlot("position", colors=[POSITION_COLOR]),
        TrackPlot(),
    ],
    model_params,
    name="Tram Route Model",
)
page  # noqa
