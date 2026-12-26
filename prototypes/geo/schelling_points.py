"""People who move to another region of Europe if too few there are like them.

Shows points that are placed in regions, and regions that know who is there. The rules
are those of geo_schelling_points in mesa-examples.
"""

import sys

from schelling import DATA, read_mainland

from mesa import Agent, Model
from mesa.experimental.continuous_space import ContinuousSpace
from mesa.experimental.geo import RegionSpace
from mesa.experimental.locations import CellLocation, ContinuousLocation


class Person(Agent):
    """A person at a point in a region."""

    position = ContinuousLocation("europe")
    region = CellLocation("regions", follows=position)

    def __init__(self, model, region, is_red):
        """Settle somewhere in a region."""
        super().__init__(model)
        self.position = model.regions.random_point(region)
        self.is_red = is_red

    @property
    def is_unhappy(self):
        """Whether too few people in this region have the same color."""
        people = self.region.agents
        alike = sum(other.is_red == self.is_red for other in people)
        return alike / len(people) < self.model.similarity_threshold

    def step(self):
        """Move to a random region if unhappy."""
        if self.is_unhappy:
            regions = self.model.regions
            goal = regions.all_cells.select_random_cell()
            self.position = regions.random_point(goal)


class GeoSchellingPoints(Model):
    """Segregation of people over the regions of Europe."""

    def __init__(self, data=DATA, red_share=0.5, similarity_threshold=0.5, n=5, rng=42):
        """Read the regions and settle n people in each."""
        super().__init__(rng=rng)
        self.similarity_threshold = similarity_threshold
        gdf = read_mainland(data)
        self.regions = RegionSpace.from_geodataframe(gdf, random=self.random)
        self.europe = ContinuousSpace(
            self.regions.dimensions, crs=gdf.crs, random=self.random
        )
        for region in self.regions:
            for _ in range(n):
                Person(self, region, self.random.random() < red_share)

    @property
    def unhappy(self):
        """The number of people who want to move."""
        return sum(person.is_unhappy for person in self.agents)

    def step(self):
        """Let everyone act once, and stop when all are happy."""
        self.agents.shuffle_do("step")
        if not self.unhappy:
            self.stop()


if __name__ == "__main__":
    model = GeoSchellingPoints(*sys.argv[1:])
    print(f"{model.unhappy} of {len(model.agents)} unhappy at the start")
    model.run_for(50)
    print(f"{model.unhappy} unhappy at t={model.time:g}")
