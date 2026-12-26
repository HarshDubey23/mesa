"""Households that leave a region of Europe if most of their neighbors are different.

Shows agents that live in regions, one in each, and look at the regions around them.
The rules are those of geo_schelling in mesa-examples.
"""

import sys
from pathlib import Path

import geopandas as gpd
import networkx as nx

from mesa import Agent, Model
from mesa.experimental.geo import RegionSpace
from mesa.experimental.locations import CellLocation

DATA = Path(__file__).parents[3] / "mesa-examples/gis"


def read_mainland(data):
    """Return the NUTS regions that are connected to each other, without islands."""
    gdf = gpd.read_file(
        Path(data) / "geo_schelling/data/nuts_rg_60M_2013_lvl_2.geojson"
    )
    a, b = gdf.sindex.query(gdf.geometry, predicate="intersects")
    parts = nx.connected_components(nx.Graph(zip(a.tolist(), b.tolist(), strict=True)))
    return gdf.iloc[sorted(max(parts, key=len))]


class Household(Agent):
    """A household in a region."""

    region = CellLocation("regions")

    def __init__(self, model, region, minority):
        """Settle in a region."""
        super().__init__(model)
        self.region = region
        self.minority = minority

    def step(self):
        """Move to an empty region if most neighbors are different."""
        neighbors = self.region.neighborhood.agents
        alike = sum(other.minority == self.minority for other in neighbors)
        if alike < len(neighbors) - alike:
            self.region = self.model.regions.select_random_empty_cell()
        else:
            self.model.happy += 1


class GeoSchelling(Model):
    """Segregation between the regions of Europe."""

    def __init__(self, data=DATA, density=0.6, minority_share=0.2, rng=42):
        """Read the regions and settle the households."""
        super().__init__(rng=rng)
        self.regions = RegionSpace.from_geodataframe(
            read_mainland(data), capacity=1, random=self.random
        )
        for region in self.regions:
            if self.random.random() < density:
                Household(self, region, self.random.random() < minority_share)
        self.happy = 0

    def step(self):
        """Let every household act once, and stop when all are happy."""
        self.happy = 0
        self.agents.shuffle_do("step")
        if self.happy == len(self.agents):
            self.stop()


if __name__ == "__main__":
    model = GeoSchelling(*sys.argv[1:])
    model.run_for(100)
    print(f"{model.happy} of {len(model.agents)} happy at t={model.time:g}")
