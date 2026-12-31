from mesa import Model
from mesa.discrete_space import OrthogonalMooreGrid
from mesa.examples.basic.schelling.agents import SchellingAgent
from mesa.experimental.data_collection import Recorder
from mesa.experimental.scenarios import Scenario


class SchellingScenario(Scenario):
    """Scenario for the Schelling model.

    Args:
        width: Width of the grid
        height: Height of the grid
        density: Initial chance for a cell to be populated (0-1)
        minority_pc: Chance for an agent to be in minority class (0-1)
        homophily: Minimum fraction of similar neighbors needed for happiness (0-1)
        radius: Search radius for checking neighbor similarity
        rng: Seed for reproducibility
    """

    height: int = 20
    width: int = 20
    density: float = 0.8
    minority_pc: float = 0.5
    homophily: float = 0.4
    radius: int = 1


class Schelling(Model):
    """Model class for the Schelling segregation model."""

    def __init__(self, scenario: SchellingScenario = SchellingScenario):
        """Create a new Schelling model.

        Args:
            scenario: SchellingScenario containing model parameters.
        """
        super().__init__(scenario=scenario)

        # Model parameters
        self.density = scenario.density
        self.minority_pc = scenario.minority_pc

        # Initialize grid
        self.grid = OrthogonalMooreGrid(
            (scenario.width, scenario.height), random=self.random, capacity=1
        )

        # Track happiness
        self.happy = 0

        # Set up data collection
        self.data_recorder = Recorder(self)
        self.data_recorder.record(
            self.states.track_model(
                "segregation",
                ["pct_similar", "pct_happy", "happy", "population", "minority_pct"],
            )
        )
        self.data_recorder.record(
            self.states.track_agents(self.agents, "agent_data", "type")
        )

        # Create agents and place them on the grid
        for cell in self.grid.all_cells:
            if self.random.random() < self.density:
                agent_type = 1 if self.random.random() < scenario.minority_pc else 0
                SchellingAgent(
                    self,
                    cell,
                    agent_type,
                    homophily=scenario.homophily,
                    radius=scenario.radius,
                )

        self.agents.do("assign_state")

    def step(self):
        """Run one step of the model."""
        self.happy = 0  # Reset counter of happy agents
        self.agents.shuffle_do("step")  # Activate all agents in random order
        self.agents.do("assign_state")
        if self.happy == len(self.agents):  # everyone is happy, the model is done
            self.stop()

    @property
    def population(self):
        """Number of agents."""
        return len(self.agents)

    @property
    def minority_pct(self):
        """Percentage of the agents that are in the minority."""
        minority = sum(1 for agent in self.agents if agent.type == 1)
        return minority / len(self.agents) * 100 if len(self.agents) > 0 else 0

    @property
    def pct_happy(self):
        """Percentage of the agents that are happy."""
        return self.happy / len(self.agents) * 100 if len(self.agents) > 0 else 0

    @property
    def pct_similar(self):
        """Percentage of all neighbors that are similar, a measure of segregation."""
        similar = self.agents.agg("num_similar", sum)
        return 100 * similar / max(self.agents.agg("num_neighbors", sum), 1)
