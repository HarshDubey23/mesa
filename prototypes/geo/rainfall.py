"""Raindrops that flow down the slopes of Crater Lake and fill it.

Shows agents that live in the cells of an elevation raster and change another layer of
it. The rules are those of rainfall in mesa-examples.
"""

import sys
from pathlib import Path

import rasterio

from mesa import Agent, Model
from mesa.experimental.geo import Raster
from mesa.experimental.locations import CellLocation

DATA = Path(__file__).parents[3] / "mesa-examples/gis"


class Raindrop(Agent):
    """An amount of water in a cell."""

    cell = CellLocation("area")

    def __init__(self, model, cell):
        """Fall into a cell."""
        super().__init__(model)
        self.flow_to(cell)

    def flow_to(self, cell):
        """Take the water to a cell, or out of the area at its edge."""
        self.cell = cell
        self.at_edge = len(cell.neighborhood) < 8
        if self.at_edge:
            self.model.outflow += 1
        else:
            cell.water += self.model.water_height

    def step(self):
        """Flow to the lowest cell nearby, or disappear at the edge."""
        if self.at_edge:
            self.remove()
            return
        lowest = min(
            (self.cell, *self.cell.neighborhood),
            key=lambda cell: cell.elevation + cell.water,
        )
        if lowest is not self.cell:
            self.cell.water -= self.model.water_height
            self.flow_to(lowest)


class Rainfall(Model):
    """Rain on Crater Lake."""

    def __init__(self, data=DATA, rain_rate=500, water_height=5, rng=42):
        """Read the elevation."""
        super().__init__(rng=rng)
        self.rain_rate = rain_rate
        self.water_height = water_height
        self.fallen = 0
        self.outflow = 0
        path = Path(data) / "rainfall/data/elevation.asc.gz"
        with rasterio.open(f"/vsigzip/{path.as_posix()}") as file:
            raster = Raster.from_dataset(file, "elevation", crs="EPSG:4326")
        self.area = raster.to_grid(random=self.random)
        self.area.create_property_layer("water", 0, dtype=int)

    def step(self):
        """Let it rain, and let all drops flow."""
        for _ in range(self.rain_rate):
            Raindrop(self, self.area.all_cells.select_random_cell())
        self.fallen += self.rain_rate
        self.agents.shuffle_do("step")


if __name__ == "__main__":
    model = Rainfall(*sys.argv[1:])
    model.run_for(20)
    print(f"{model.fallen} drops fell and {model.outflow} flowed out")
    print(f"The deepest water is {model.area.water.max()}")
