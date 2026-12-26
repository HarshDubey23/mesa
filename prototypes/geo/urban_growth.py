"""A city that grows into the cells around it.

Shows a raster in which the cells themselves act, without agents. The rules are those
of urban_growth in mesa-examples.
"""

import sys
from pathlib import Path

import numpy as np
import rasterio

from mesa import Model
from mesa.experimental.geo import Raster

DATA = Path(__file__).parents[3] / "mesa-examples/gis"
CRS = "EPSG:3857"


def read_raster(data, names):
    """Return a raster with a layer for each file, which have no CRS."""
    layers = {}
    for name in names:
        path = Path(data) / f"urban_growth/data/{name}_santafe.asc.gz"
        with rasterio.open(f"/vsigzip/{path.as_posix()}") as file:
            raster = Raster.from_dataset(file, name, crs=CRS)
        layers |= raster.layers
    return Raster(
        layers, origin=raster.origin, cell_size=raster.cell_size, crs=raster.crs
    )


class UrbanGrowth(Model):
    """The growth of Santa Fe."""

    def __init__(
        self,
        data=DATA,
        dispersion=20,
        spread=27,
        breed=5,
        slope_resistance=50,
        critical_slope=25,
        rng=42,
    ):
        """Read the maps and decide where can be built."""
        super().__init__(rng=rng)
        self.spread = spread / 100
        self.breed = breed / 100
        raster = read_raster(data, ("urban", "slope", "excluded"))
        raster.layers["urban"] = raster["urban"] == 2
        self.city = raster.to_grid(random=self.random)
        self.dispersion = dispersion * 0.005 * np.hypot(*raster.shape)

        # The steeper, the less likely. A cell with an unknown slope can be built on
        slope = raster["slope"]
        chance = np.clip((critical_slope - 1 - slope) / critical_slope, 0, 1)
        chance = np.where(slope == -9999, 1, chance ** (slope_resistance / 200))
        suitable = self.rng.random(raster.shape) < chance
        self.city.add_property_layer("suitable", suitable & (raster["excluded"] != 0))
        self.city.create_property_layer("new", False, dtype=bool)

    @property
    def urbanized(self):
        """The share of the area that is urban."""
        return self.city.urban.mean()

    def build(self, cell):
        """Build in a cell, if possible."""
        if cell.suitable and not cell.urban:
            cell.urban = True
            cell.new = True

    def step(self):
        """Build in a few random places, and then around what is there."""
        for _ in range(int(np.ceil(self.dispersion))):
            self.build(self.city.all_cells.select_random_cell())

        cells = list(self.city)
        self.random.shuffle(cells)
        for cell in cells:
            if not cell.urban:
                continue
            near = list(cell.neighborhood)
            if cell.new:
                if self.random.random() < self.breed:
                    for other in self.random.choices(near, k=2):
                        self.build(other)
                cell.new = False
            if self.random.random() < self.spread:
                free = [other for other in near if not other.urban]
                if free and len(near) - len(free) > 1:
                    self.build(self.random.choice(free))


if __name__ == "__main__":
    model = UrbanGrowth(*sys.argv[1:])
    print(f"{model.urbanized:.1%} urban at the start")
    model.run_for(5)
    print(f"{model.urbanized:.1%} at t={model.time:g}")
