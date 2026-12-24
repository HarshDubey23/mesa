"""Abstract Base class for building cell-based spatial environments.

DiscreteSpace provides the core functionality needed by all cell-based spaces:
- Cell creation and tracking
- Agent-cell relationship management
- Property Layer support
- Random selection capabilities
- Capacity management

This serves as the foundation for specific space implementations like grids
and networks, ensuring consistent behavior and shared functionality across
different space types. All concrete cell space implementations (grids, networks, etc.)
inherit from this class.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from functools import cached_property
from random import Random
from typing import Any, ClassVar, TypeVar

import numpy as np

from mesa.agent import AgentSet
from mesa.discrete_space.cell import Cell
from mesa.discrete_space.cell_collection import CellCollection
from mesa.discrete_space.property_layers import PropertyLayersMixin
from mesa.exceptions import CellMissingException, CellNotEmptyException, SpaceException
from mesa.utils import INT_TYPES

T = TypeVar("T", bound=Cell)


class DiscreteSpace[T: Cell](PropertyLayersMixin, ABC):
    """Base class for all discrete spaces.

    Attributes:
        capacity (int): The capacity of the cells in the discrete space
        all_cells (CellCollection): The cells composing the discrete space
        random (Random): The random number generator
        cell_klass (Type) : the class of the cells of this space. Every space has its own, which is a subclass
            of the class that was passed.
        empties (CellCollection) : collection of all cells that are empty
        property_layers (dict[str, np.ndarray]): the property layers of the discrete space, by name. The value
            of a cell is at ``array[cell.coordinate]``.

    Notes:
        A `UserWarning` is issued if `random=None`. You can resolve this warning by explicitly
        passing a random number generator. In most cases, this will be the seeded random number
        generator in the model. So, you would do `random=self.random` in a `Model` or `Agent` instance.

    """

    # The class that the cells of this kind of space have to be based on
    _cell_base: ClassVar[type[Cell]] = Cell

    @staticmethod
    def _check_capacity(capacity: int | np.integer) -> int:
        """Return capacity as a plain int, raising if it is not a valid capacity."""
        if isinstance(capacity, bool | np.bool_) or not isinstance(capacity, INT_TYPES):
            raise TypeError(
                "capacity must be an integer, or None for no limit, "
                f"got {type(capacity).__name__}."
            )
        if capacity < 0:
            raise ValueError(f"capacity must not be negative, got {capacity}.")
        return int(capacity)

    def __init__(
        self,
        capacity: int | np.integer | None = None,
        cell_klass: type[T] = Cell,
        random: Random | None = None,
    ):
        """Instantiate a DiscreteSpace.

        Args:
            capacity: the maximum number of agents in a cell, as a Python or NumPy
                integer, or None for no limit
            cell_klass: the class for all cells
            random: random number generator

        Raises:
            TypeError: if capacity is not an integer or None, or if cell_klass is
                not a cell class for this kind of space
            ValueError: if capacity is negative
        """
        super().__init__()
        if not issubclass(cell_klass, self._cell_base):
            raise TypeError(
                f"The cells of a {type(self).__name__} must be based on "
                f"{self._cell_base.__name__}, but {cell_klass.__name__} is not a "
                "subclass of it."
            )
        self.capacity = None if capacity is None else self._check_capacity(capacity)
        self._cells: dict[tuple[int, ...], T] = {}
        if random is None:
            warnings.warn(
                "Random number generator not specified, this can make models non-reproducible. Please pass a random number generator explicitly",
                UserWarning,
                stacklevel=2,
            )
            random = Random()
        self.random = random
        self.cell_klass = self._create_cell_class(cell_klass)
        self.property_layers: dict[str, np.ndarray] = {}
        self._read_only_layers: set[str] = set()
        self._layer_defaults: dict[str, Any] = {}
        # The number of coordinates, and those that no cell has at the moment
        self._n_coordinates = 0
        self._free_coordinates: list[int] = []

        self._empties: dict[tuple[int, ...], None] = {}

    @property
    def cutoff_empties(self):  # noqa
        return 7.953 * len(self._cells) ** 0.384

    @property
    def agents(self) -> AgentSet:
        """Return an AgentSet with the agents in the space."""
        return AgentSet(self.all_cells.agents, random=self.random)

    @abstractmethod
    def _connect_cells(self) -> None: ...

    @abstractmethod
    def find_nearest_cell(self, position: np.ndarray) -> T:
        """Find the cell at or nearest to the given position."""

    @property
    def _layer_shape(self) -> tuple[int, ...]:
        """One value per cell, for a space whose coordinates are 0 to n - 1."""
        return (self._n_coordinates,)

    def _register_cell(self, cell: T) -> None:
        """Give a cell a coordinate and make it part of this space.

        A cell keeps its coordinate while it is in the space. The coordinate of a
        removed cell goes to the next cell that is added.
        """
        if self._free_coordinates:
            cell.coordinate = self._free_coordinates.pop()
        else:
            cell.coordinate = self._n_coordinates
            self._n_coordinates += 1
        self._cells[cell.coordinate] = cell
        self.__dict__.pop("all_cells", None)
        self._update_layers(cell.coordinate, added=True)

    def _cell_of(self, agent) -> T | None:
        """Return a cell of this space that the agent is in, or None.

        Looks at ``agent.cell`` and at the agent's declared locations, so it works
        for any agent, whatever its locations are called.
        """
        cells = self._cells
        cell = getattr(agent, "cell", None)
        if isinstance(cell, Cell) and cells.get(cell.coordinate) is cell:
            return cell
        state = agent.__dict__
        for location in agent._mesa_locations:
            cell = state.get(location._key)
            if isinstance(cell, Cell) and cells.get(cell.coordinate) is cell:
                return cell
        return None

    def add_cell(self, cell: T):
        """Add a cell to the space.

        The space gives the cell its coordinate, which is the next integer. The
        cell also moves to the cell class of this space.

        Args:
            cell: cell to add. It is made with the class that was passed to the
                space as cell_klass, without a coordinate.

        Note:
            Discrete spaces rely on caching neighborhood relations for speedups. Adding or removing cells and
            connections at runtime is possible. However, only the caches of cells directly affected will be cleared. So
            if you rely on getting neighborhoods of cells with a radius higher than 1, these might not be cleared
            correctly if you are adding or removing cells and connections at runtime.

        Raises:
            TypeError: If the cell is of another class, or belongs to another space.
            ValueError: If the cell is already in this space, or if it was made with
                another coordinate than the space gives it.
        """
        self._check_new_cell(cell)
        cell.__class__ = self.cell_klass
        if cell.random is None:
            cell.random = self.random
        self._register_cell(cell)

    def _check_new_cell(self, cell: T) -> None:
        """Raise if the cell can't be added to this space."""
        base = self.cell_klass.__bases__[0]
        if type(cell) is self.cell_klass:
            raise ValueError(f"{cell} is already in this space.")
        if type(cell) is not base:
            raise TypeError(
                f"The cells of this space are of class {base.__name__}. Got a "
                f"{type(cell).__name__} of another class, or of another space."
            )
        elif cell.coordinate not in (None, self._n_coordinates):
            raise ValueError(
                f"The space gives a new cell its coordinate, which is "
                f"{self._n_coordinates}, but the cell already has coordinate "
                f"{cell.coordinate}. Leave the coordinate out."
            )

    def remove_cell(self, cell: T):
        """Remove a cell from the space.

        Note:
            Discrete spaces rely on caching neighborhood relations for speedups. Adding or removing cells and
            connections at runtime is possible. However, only the caches of cells directly affected will be cleared. So
            if you rely on getting neighborhoods of cells with a radius higher than 1, these might not be cleared
            correctly if you are adding or removing cells and connections at runtime.

        Raises:
            CellMissingException: If the cell does not belong to this space.
            CellNotEmptyException: If the cell contains one or more agents.

        """
        self._validate_cell_removal(cell)
        neighbors = cell.neighborhood
        self._cells.pop(cell.coordinate)

        self.__dict__.pop("all_cells", None)

        # iterate over all neighbors
        for neighbor in neighbors.cells:
            neighbor.disconnect(cell)
            cell.disconnect(neighbor)
        self._release_cell(cell)

    def _release_cell(self, cell: T) -> None:
        """Make a removed cell the same as one that was never in a space."""
        cell.__class__ = self.cell_klass.__bases__[0]
        self._free_coordinates.append(cell.coordinate)
        self._update_layers(cell.coordinate, added=False)
        cell.coordinate = None

    def _validate_cell_removal(self, cell: T) -> None:
        """Ensure a cell belongs to this space and is empty before removal."""
        if self._cells.get(cell.coordinate) is not cell:
            raise CellMissingException(cell.coordinate)
        if not cell.is_empty:
            raise CellNotEmptyException(cell.coordinate, len(cell.agents))

    def add_connection(self, cell1: T, cell2: T):
        """Add a connection between the two cells.

        Note:
            Discrete spaces rely on caching neighborhood relations for speedups. Adding or removing cells and
            connections at runtime is possible. However, only the caches of cells directly affected will be cleared. So
            if you rely on getting neighborhoods of cells with a radius higher than 1, these might not be cleared
            correctly if you are adding or removing cells and connections at runtime.

        """
        cell1.connect(cell2)
        cell2.connect(cell1)

    def remove_connection(self, cell1: T, cell2: T):
        """Remove a connection between the two cells.

        Note:
            Discrete spaces rely on caching neighborhood relations for speedups. Adding or removing cells and
            connections at runtime is possible. However, only the caches of cells directly affected will be cleared. So
            if you rely on getting neighborhoods of cells with a radius higher than 1, these might not be cleared
            correctly if you are adding or removing cells and connections at runtime.

        """
        cell1.disconnect(cell2)
        cell2.disconnect(cell1)

    @cached_property
    def all_cells(self):
        """Return all cells in space."""
        return CellCollection(
            {cell: cell._agents for cell in self._cells.values()}, random=self.random
        )

    def __iter__(self):  # noqa
        return iter(self._cells.values())

    def __getitem__(self, key: tuple[int, ...]) -> T:  # noqa: D105
        try:
            return self._cells[key]
        except KeyError as e:
            raise CellMissingException(key) from e

    @property
    def empties(self) -> CellCollection[T]:
        """Return all empty in spaces."""
        return self.all_cells.select(lambda cell: cell.is_empty)

    def select_random_empty_cell(self) -> T:
        """Select random empty cell.

        Raises:
            SpaceException: if the space holds no empty cell.

        """
        empties = list(self.empties)
        if not empties:
            raise SpaceException(
                f"{type(self).__name__} is completely full. No empty cells "
                "available. Cannot select a random empty cell."
            )
        return self.random.choice(empties)

    def __getstate__(self) -> dict[str, Any]:
        """Return the state, with the class that the cells are based on."""
        state = dict(super().__getstate__())
        # The class of the cells is made at run time, so it can't be pickled
        state["cell_klass"] = self.cell_klass.__bases__[0]
        return state

    def __setstate__(self, state):
        """Set the state of the discrete space and rebuild the connections.

        The cells are restored as instances of the class they are based on. They
        move to a new class for this space, which gets the accessors of the
        property layers.
        """
        self.__dict__ = state

        self.cell_klass = self._create_cell_class(self.cell_klass)
        for name, layer in self.property_layers.items():
            self._set_layer_accessor(name)
            if isinstance(layer, np.ma.MaskedArray):
                layer.harden_mask()  # pickling doesn't keep the mask hard

        for cell in self._cells.values():
            cell.__class__ = self.cell_klass
            cell.connections = {
                key: self._cells[coord] for key, coord in cell.connections.items()
            }
