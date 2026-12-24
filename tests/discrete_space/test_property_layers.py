"""Tests for property layers in every discrete space, and for the cells of a network."""

import copy
import gc
import pickle
import random
import weakref

import networkx as nx
import numpy as np
import pytest

from mesa import Model
from mesa.discrete_space import (
    Cell,
    CellAgent,
    GridCell,
    HexGrid,
    Network,
    NetworkCell,
    OrthogonalMooreGrid,
    VoronoiCell,
    VoronoiGrid,
)
from mesa.exceptions import CellMissingException

NODES = ["a", 7, ("b", 1), 0]


def _network(graph_class=nx.Graph, **kwargs):
    graph = graph_class()
    graph.add_nodes_from(NODES)
    nx.add_path(graph, NODES)
    return Network(graph, random=random.Random(42), **kwargs)


def _voronoi(**kwargs):
    points = [(0, 0), (4, 0), (0, 4), (4, 4), (2, 2)]
    return VoronoiGrid(points, random=random.Random(42), **kwargs)


SPACES = {
    "moore": lambda: OrthogonalMooreGrid((3, 4), random=random.Random(42)),
    "moore_3d": lambda: OrthogonalMooreGrid((3, 4, 2), random=random.Random(42)),
    "hex": lambda: HexGrid((3, 4), random=random.Random(42)),
    "voronoi": _voronoi,
    "network": _network,
    "directed": lambda: _network(nx.DiGraph),
}
CHANGING = ["voronoi", "network", "directed"]


@pytest.fixture(params=SPACES)
def space(request):
    """Return one space of every kind."""
    return SPACES[request.param]()


def _copies(space):
    return [copy.deepcopy(space), pickle.loads(pickle.dumps(space))]  # noqa: S301


# ============================================================
# Layers in every space
# ============================================================


def test_layer_and_cells_share_values(space):
    """A cell reads and writes its value at its coordinate in the array."""
    layer = space.create_property_layer("sugar", default_value=1, dtype=int)
    assert layer is space.sugar is space.property_layers["sugar"]
    assert layer.size == len(space.all_cells)

    for i, cell in enumerate(space):
        assert cell.sugar == 1
        cell.sugar = i
        assert layer[cell.coordinate] == i
    np.testing.assert_array_equal(layer.ravel(), np.arange(layer.size))

    layer += 10
    assert [cell.sugar for cell in space] == [10 + i for i in range(layer.size)]


def test_add_existing_array(space):
    """An array of the right shape is used as it is, another shape raises."""
    shape = space.create_property_layer("first").shape
    array = np.random.default_rng(42).random(shape)
    space.add_property_layer("rain", array)
    assert space.rain is array
    assert all(cell.rain == array[cell.coordinate] for cell in space)

    with pytest.raises(ValueError, match="does not match"):
        space.add_property_layer("snow", np.zeros((*shape, 2)))
    assert "snow" not in space.property_layers


def test_remove_layer(space):
    """After removing a layer, its name is free again."""
    space.create_property_layer("sugar")
    space.remove_property_layer("sugar")
    cell = next(iter(space))
    assert not hasattr(cell, "sugar")
    assert not hasattr(space, "sugar")
    space.create_property_layer("sugar", default_value=3.0)
    assert cell.sugar == 3.0


@pytest.mark.parametrize("name", ["capacity", "agents", "random"])
def test_name_in_use_raises(space, name):
    """A layer can't replace an attribute of the space or its cells."""
    with pytest.raises(ValueError, match="conflicts with"):
        space.create_property_layer(name)
    assert name not in space.property_layers


def test_layers_survive_copy_and_pickle(space):
    """Layers stay connected to the cells of the copy, and only to those."""
    space.create_property_layer("sugar", default_value=1.0)
    space.create_property_layer("rock", default_value=2.0, read_only=True)
    for restored in _copies(space):
        again = pickle.loads(pickle.dumps(restored))  # noqa: S301
        for other in (restored, again):
            assert {type(cell) for cell in other} == {other.cell_klass}
            assert other.cell_klass is not space.cell_klass
            for cell in other:
                cell.sugar = 5.0
                assert other.sugar[cell.coordinate] == 5.0
                with pytest.raises(AttributeError):
                    cell.rock = 1.0
                assert other[cell.coordinate] is cell
                for neighbor in cell.connections.values():
                    assert neighbor is other[neighbor.coordinate]
    assert all(cell.sugar == 1.0 for cell in space)


def test_layers_of_two_spaces_are_separate(space):
    """A layer only gives an accessor to the cells of its own space."""
    other = copy.deepcopy(space)
    space.create_property_layer("sugar")
    assert not hasattr(next(iter(other)), "sugar")
    assert not hasattr(space.cell_klass.__bases__[0], "sugar")


def test_neighborhood_mask(space):
    """The mask has the shape of a layer and marks the neighborhood."""
    layer = space.create_property_layer("sugar")
    cell = next(iter(space))
    mask = space.get_neighborhood_mask(cell.coordinate, include_center=False)
    assert mask.shape == layer.shape
    assert {c for c in space if mask[c.coordinate]} == set(cell.neighborhood)


@pytest.mark.parametrize("kind", SPACES)
def test_space_is_garbage_collected(kind):
    """The cell class of a space and its layers don't stay in memory."""
    space = SPACES[kind]()
    copy.deepcopy(space)
    space.create_property_layer("sugar")
    references = [weakref.ref(space.cell_klass), weakref.ref(space.sugar)]
    del space
    gc.collect()
    assert [reference() for reference in references] == [None, None]


@pytest.mark.parametrize("kind", CHANGING)
def test_empty_is_a_normal_attribute_outside_grids(kind):
    """Networks and Voronoi grids have no layer for empty cells yet."""
    space = SPACES[kind]()
    assert space.property_layers == {}
    cell = space[0]
    agent = CellAgent(Model(rng=42))
    agent.cell = cell
    assert not cell.empty
    with pytest.raises(ValueError, match="conflicts with"):
        space.create_property_layer("empty")


# ============================================================
# Changing a space
# ============================================================


def _new_cell(space):
    if isinstance(space, Network):
        return NetworkCell("new", position=(5.0, 5.0))
    return VoronoiCell(position=(5.0, 5.0))


@pytest.mark.parametrize("kind", CHANGING)
def test_layers_follow_the_cells(kind):
    """A layer has the values of the cells that are in the space."""
    space = SPACES[kind]()
    space.create_property_layer("heat", default_value=20.0)
    space.create_property_layer("sick", default_value=0, dtype=int)
    for i, cell in enumerate(space):
        cell.heat, cell.sick = 30.0 + i, i
    n = len(space.all_cells)

    removed = space[1]
    space.remove_cell(removed)
    assert not hasattr(removed, "heat")
    for new_space in [*_copies(space), space]:
        # Writing to the whole layer doesn't bring the gap back
        new_space.heat += 1
        new_space.sick[:] = 2
        cells = list(new_space)
        assert new_space.heat.count() == new_space.sick.count() == n - 1
        assert new_space.heat.mean() == np.mean([cell.heat for cell in cells])
        assert new_space.sick.sum() == 2 * (n - 1)
        assert np.isnan(np.ma.getdata(new_space.heat)[1])

    # A new cell fills the gap, with the default value
    cell = _new_cell(space)
    space.add_cell(cell)
    assert cell.coordinate == 1
    assert (cell.heat, cell.sick) == (20.0, 0)
    assert type(space.heat) is np.ndarray


@pytest.mark.parametrize("kind", CHANGING)
def test_layer_grows_without_a_gap(kind):
    """Without a gap the array grows. Writing to the old array raises."""
    space = SPACES[kind]()
    saved = space.create_property_layer("heat", default_value=20.0)
    n = len(space.all_cells)

    space.add_cell(_new_cell(space))
    assert space.heat.shape == (n + 1,)
    space[n].heat = 5
    space[0].heat = 7
    assert (space.heat[n], space.heat[0]) == (5, 7)
    with pytest.raises(ValueError, match="read-only"):
        saved += 1


@pytest.mark.parametrize("kind", CHANGING)
def test_added_cell_belongs_to_the_space(kind):
    """An added cell gets the next coordinate and the layers made afterwards."""
    space = SPACES[kind]()
    n = len(space.all_cells)
    cell = _new_cell(space)
    space.add_cell(cell)

    assert cell.coordinate == n
    assert space[n] is cell
    assert type(cell) is space.cell_klass
    assert cell.random is space.random
    space.create_property_layer("sugar", default_value=2.0)
    assert cell.sugar == 2.0
    for restored in _copies(space):
        assert restored[n].sugar == 2.0


@pytest.mark.parametrize("kind", CHANGING)
def test_coordinate_of_a_removed_cell_is_reused(kind):
    """The array keeps its size while cells come and go."""
    space = SPACES[kind]()
    space.create_property_layer("heat")
    n = len(space.all_cells)
    for _ in range(50):
        space.remove_cell(space[1])
        with pytest.raises(CellMissingException):
            space[1]
        space.add_cell(_new_cell(space))
    assert space.heat.shape == (n,)


@pytest.mark.parametrize("kind", CHANGING)
def test_removed_cell_can_be_added_to_a_copy(kind):
    """A removed cell can come back in the model and in every copy of it."""
    space = SPACES[kind]()
    removed = space[1]
    space.remove_cell(removed)

    for new_space, cell in [*_copies((space, removed)), (space, removed)]:
        new_space.add_cell(cell)
        new_space.add_connection(cell, new_space[0])
        assert cell in new_space.all_cells
        assert type(cell) is new_space.cell_klass


@pytest.mark.parametrize("kind", CHANGING)
def test_connect_only_cells_that_are_in_a_space(kind):
    """Connections are stored by coordinate, which a new cell doesn't have yet."""
    space = SPACES[kind]()
    before = {cell: dict(cell.connections) for cell in space}
    edges = list(space.G.edges) if isinstance(space, Network) else None
    cell = _new_cell(space)

    for pair in [(cell, space[0]), (space[0], cell)]:
        with pytest.raises(ValueError, match="before you connect it"):
            space.add_connection(*pair)
    assert {cell: cell.connections for cell in space} == before
    assert not cell.connections
    if edges is not None:
        assert list(space.G.edges) == edges

    space.add_cell(cell)
    space.add_connection(space[0], cell)
    assert cell in space[0].neighborhood


@pytest.mark.parametrize("kind", CHANGING)
def test_add_cell_refuses_other_cells(kind):
    """A cell of another class or space, or one that is already in it, raises."""
    space = SPACES[kind]()
    cells = list(space)

    class Special(type(_new_cell(space))):
        pass

    for cell in (GridCell((0, 0)), Special(1), SPACES[kind]()[0]):
        with pytest.raises(TypeError, match="another space"):
            space.add_cell(cell)
    with pytest.raises(ValueError, match="already in this space"):
        space.add_cell(cells[0])
    assert list(space) == cells


def test_add_cell_refuses_a_chosen_coordinate():
    """The space gives the coordinate, so one that differs raises."""
    space = _voronoi()
    with pytest.raises(ValueError, match="Leave the coordinate out"):
        space.add_cell(VoronoiCell(99, position=(1, 1)))
    space.add_cell(VoronoiCell(5, position=(1, 1)))
    assert space[5].coordinate == 5


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: OrthogonalMooreGrid((2, 2), cell_klass=Cell), "GridCell"),
        (lambda: _network(cell_klass=GridCell), "NetworkCell"),
        (lambda: _voronoi(cell_klass=Cell), "VoronoiCell"),
    ],
)
@pytest.mark.filterwarnings("ignore:Random number generator")
def test_cell_class_has_to_fit_the_space(make, match):
    """Another kind of cell class raises when the space is made."""
    with pytest.raises(TypeError, match=f"based on {match}"):
        make()


def test_voronoi_cells_have_a_polygon_and_an_area():
    """They are set by the grid, survive a copy, and are None for a new cell."""
    grid = _voronoi()
    assert sum(cell.area for cell in grid) == pytest.approx(16)
    added = VoronoiCell(position=(1.0, 1.0))
    grid.add_cell(added)
    for other in (grid, *_copies(grid)):
        for cell, original in zip(other, grid, strict=True):
            assert cell.area == original.area
        np.testing.assert_array_equal(other[4].polygon, grid[4].polygon)
        assert other[5].polygon is None
        assert other[5].area is None


# ============================================================
# Network
# ============================================================


@pytest.mark.parametrize("graph_class", [nx.Graph, nx.DiGraph])
def test_network_coordinates_and_node_ids(graph_class):
    """Coordinates follow the order of the nodes, and node ids have a lookup."""
    network = _network(graph_class)
    assert [cell.coordinate for cell in network] == [0, 1, 2, 3]
    assert [cell.node_id for cell in network] == NODES
    assert list(network.by_node_id) == NODES
    for i, node in enumerate(NODES):
        assert network[i] is network.by_node_id[node]
        neighbors = {c.node_id for c in network[i].connections.values()}
        assert neighbors == set(network.G.neighbors(node))


def test_node_id_as_coordinate_points_to_by_node_id():
    """Looking up a cell by its node, as before Mesa 4, says what to use instead."""
    with pytest.raises(CellMissingException) as exc_info:
        _network()["a"]
    assert exc_info.value.__notes__ == [
        "'a' is a node of the graph. Use by_node_id['a'] to get its cell."
    ]
    with pytest.raises(CellMissingException) as exc_info:
        _network()["z"]
    assert not hasattr(exc_info.value, "__notes__")


def test_by_node_id_is_a_read_only_mapping():
    """It works like a dict, except that it can't be changed."""
    network = _network()
    assert len(network.by_node_id) == 4
    assert "a" in network.by_node_id
    assert "z" not in network.by_node_id
    assert network.by_node_id.get("z") is None
    with pytest.raises(TypeError):
        network.by_node_id["z"] = network[0]
    for missing in (lambda: network.by_node_id["z"], lambda: network[99]):
        with pytest.raises(CellMissingException, match=r"^Cell at coordinate \w+ does"):
            missing()
        with pytest.raises(KeyError):
            missing()


@pytest.mark.parametrize("graph_class", [nx.Graph, nx.DiGraph])
def test_network_changes_follow_node_ids(graph_class):
    """Adding and removing keeps the graph, the cells and the lookup the same."""
    network = _network(graph_class)
    cell = NetworkCell("new", position=(1, 1))
    network.add_cell(cell)
    network.add_connection(network.by_node_id["a"], cell)
    assert network.G.has_edge("a", "new")
    assert cell in network.by_node_id["a"].neighborhood
    with pytest.raises(ValueError, match="already has a cell for 'new'"):
        network.add_cell(NetworkCell("new"))

    network.remove_connection(network.by_node_id["a"], cell)
    assert not network.G.has_edge("a", "new")

    network.remove_cell(network.by_node_id[7])
    assert set(network.G) == set(network.by_node_id) == {"a", ("b", 1), 0, "new"}
    assert not network.by_node_id["a"].connections

    for restored in _copies(network):
        assert list(restored.by_node_id) == list(network.by_node_id)
        for node, other in restored.by_node_id.items():
            assert other.node_id == node
            assert restored[other.coordinate] is other


def test_custom_network_cell():
    """A subclass of NetworkCell keeps its own attributes, also in a copy."""
    network = _network(cell_klass=Station)
    network.by_node_id["a"].trains = 5
    network.create_property_layer("passengers")
    for restored in _copies(network):
        cell = restored.by_node_id["a"]
        assert isinstance(cell, Station)
        assert cell.trains == 5
        cell.passengers = 3.0
        assert restored.passengers[0] == 3.0


class Station(NetworkCell):
    """A network cell with an extra attribute."""

    __slots__ = ["trains"]
