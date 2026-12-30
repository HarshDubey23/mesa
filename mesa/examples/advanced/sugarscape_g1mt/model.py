from pathlib import Path

import numpy as np

import mesa
from mesa.discrete_space import OrthogonalVonNeumannGrid
from mesa.examples.advanced.sugarscape_g1mt.agents import Trader
from mesa.experimental.data_collection import Recorder
from mesa.experimental.scenarios import Scenario
from mesa.time import Schedule


# Helper Functions
def geometric_mean(list_of_prices):
    """
    find the geometric mean of a list of prices
    """
    # protects against an invalid value if no prices
    if len(list_of_prices) == 0:
        return np.nan
    return np.exp(np.log(list_of_prices).mean())


def price_spread(list_of_prices):
    """
    find the standard deviation of the logarithm of a list of prices
    """
    if len(list_of_prices) == 0:
        return np.nan
    return np.log(list_of_prices).std()


class SugarScapeScenario(Scenario):
    """Sugarscape scenario class."""

    initial_population: int = 200
    endowment_min: int = 25
    endowment_max: int = 50
    metabolism_min: int = 1
    metabolism_max: int = 5
    vision_min: int = 1
    vision_max: int = 5
    enable_trade: bool = True


class SugarscapeG1mt(mesa.Model):
    """
    Manager class to run Sugarscape with Traders
    """

    def __init__(self, scenario: SugarScapeScenario = SugarScapeScenario):
        super().__init__(scenario=scenario)
        # Initiate width and height of sugarscape
        self.width = 50
        self.height = 50

        # Initiate population attributes
        self.enable_trade = self.scenario.enable_trade

        # initiate mesa grid class
        self.grid = OrthogonalVonNeumannGrid(
            (self.width, self.height), torus=False, random=self.random
        )
        # The trades of the last step, with a row for each trade
        self.trades = self.states.track_table(
            "trades",
            ["trader", "partner", "price"],
            clear_schedule=Schedule(interval=1),
            schema={"trader": int, "partner": int, "price": float},
        )
        self.data_recorder = Recorder(self)
        self.data_recorder.record(self.trades)
        self.data_recorder.record(
            self.states.track_model(
                "model_data", ["n_traders", "trade_volume", "price", "price_spread"]
            )
        )

        # read in landscape file from supplementary material
        self.sugar_distribution = np.genfromtxt(Path(__file__).parent / "sugar-map.txt")
        self.spice_distribution = np.flip(self.sugar_distribution, 1)

        self.grid.add_property_layer("sugar", self.sugar_distribution)
        self.grid.add_property_layer("spice", self.spice_distribution)

        n = self.scenario.initial_population
        Trader.create_agents(
            self,
            self.scenario.initial_population,
            self.random.sample(self.grid.all_cells.cells, k=n),
            sugar=self.rng.integers(
                self.scenario.endowment_min,
                self.scenario.endowment_max,
                (n,),
                endpoint=True,
            ),
            spice=self.rng.integers(
                self.scenario.endowment_min,
                self.scenario.endowment_max,
                (n,),
                endpoint=True,
            ),
            metabolism_sugar=self.rng.integers(
                self.scenario.metabolism_min,
                self.scenario.metabolism_max,
                (n,),
                endpoint=True,
            ),
            metabolism_spice=self.rng.integers(
                self.scenario.metabolism_min,
                self.scenario.metabolism_max,
                (n,),
                endpoint=True,
            ),
            vision=self.rng.integers(
                self.scenario.vision_min,
                self.scenario.vision_max,
                (n,),
                endpoint=True,
            ),
        )

    def step(self):
        """
        Unique step function that does staged activation of sugar and spice
        and then randomly activates traders
        """
        self.grid.sugar[:] = np.minimum(self.grid.sugar + 1, self.sugar_distribution)
        self.grid.spice[:] = np.minimum(self.grid.spice + 1, self.spice_distribution)

        # step trader agents
        self.agents.shuffle_do("step")
        if self.enable_trade:
            self.agents.shuffle_do("trade_with_neighbors")

    @property
    def n_traders(self):
        """Number of traders that are alive."""
        return len(self.agents)

    @property
    def trade_volume(self):
        """Number of trades in the last step."""
        return len(self.trades.data)

    @property
    def price(self):
        """Geometric mean of the prices of the last step."""
        return geometric_mean([trade["price"] for trade in self.trades.data])

    @property
    def price_spread(self):
        """Standard deviation of the logarithm of the prices of the last step."""
        return price_spread([trade["price"] for trade in self.trades.data])
