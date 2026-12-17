import itertools
import os
import re
import time

import ase.io
import ase.neighborlist
import numpy as np
import pytest

import vesin
from _utils import (
    TEST_CUTOFFS,
    TEST_SYSTEMS,
    canonical_half_pair,
    periodic_face_distances,
)
from vesin import NeighborList


CURRENT_DIR = os.path.dirname(os.path.realpath(__file__))


def sort_neighbors(i, j, S, D, d):
    ijS = np.concatenate(
        (
            i.astype(np.int64).reshape(-1, 1),
            j.astype(np.int64).reshape(-1, 1),
            S.astype(np.int64).reshape(-1, 3),
        ),
        axis=1,
    )
    assert ijS.dtype == np.int64

    sort_indices = np.lexsort(np.flip(ijS, axis=1).T)
    return (
        i[sort_indices],
        j[sort_indices],
        S[sort_indices],
        D[sort_indices],
        d[sort_indices],
    )


def ase_neighbors(system, cutoff):
    atoms = ase.Atoms(
        positions=system.points,
        cell=system.box,
        pbc=system.periodic,
    )
    return sort_neighbors(*ase.neighborlist.neighbor_list("ijSDd", atoms, cutoff))


def vesin_neighbors(system, cutoff):
    calculator = NeighborList(
        cutoff=cutoff,
        full_list=True,
        algorithm="cell_list",
    )

    neighbors = calculator.compute(
        points=system.points,
        box=system.box,
        periodic=system.periodic,
        quantities="ijSDd",
    )

    return sort_neighbors(*neighbors)


@pytest.mark.parametrize("system", TEST_SYSTEMS, ids=[s.name for s in TEST_SYSTEMS])
@pytest.mark.parametrize("cutoff", TEST_CUTOFFS)
def test_systems_avoid_the_cutoff(system, cutoff):
    """
    No pair in a test system may sit exactly on one of the cutoffs we sweep, so we can
    compare different implementations that might differ only by a couple of ULP.
    """
    points = np.asarray(system.points, dtype=np.float64)
    box = np.asarray(system.box, dtype=np.float64)

    # enough images to cover everything the cutoff can reach along each
    # periodic direction, with one to spare
    face_distances = periodic_face_distances(system)
    periodic = [dim for dim, value in enumerate(system.periodic) if value]

    reach = [0, 0, 0]
    for index, dim in enumerate(periodic):
        reach[dim] = int(np.ceil(cutoff / face_distances[index])) + 1

    shifts = np.array(
        [
            [x, y, z]
            for x in range(-reach[0], reach[0] + 1)
            for y in range(-reach[1], reach[1] + 1)
            for z in range(-reach[2], reach[2] + 1)
        ]
    )
    offsets = shifts @ box

    closest = np.inf
    for i in range(len(points)):
        vectors = (points - points[i])[:, None, :] + offsets[None, :, :]
        distances = np.linalg.norm(vectors, axis=2)
        # drop the atom paired with itself at the zero shift
        distances = distances[distances > 0.0]
        if len(distances) > 0:
            closest = min(closest, float(np.min(np.abs(distances - cutoff))))

    assert closest > 1e-9, (
        f"{system.name} has a pair {closest:.3e} A from the cutoff of {cutoff}, "
        f"which is too close for the backends to agree on"
    )


@pytest.mark.parametrize("system", TEST_SYSTEMS, ids=[s.name for s in TEST_SYSTEMS])
@pytest.mark.parametrize("cutoff", TEST_CUTOFFS)
@pytest.mark.parametrize("transform", ["none", "rotate", "rotate_and_translate"])
def test_against_ase(system, cutoff, transform):
    if transform == "none":
        pass
    elif transform == "rotate":
        system = system.transform(translate=False)
    elif transform == "rotate_and_translate":
        system = system.transform(translate=True)
    else:
        raise ValueError(f"Unknown transform: {transform}")

    expected_i, expected_j, expected_S, expected_D, expected_d = ase_neighbors(
        system, cutoff
    )
    actual_i, actual_j, actual_S, actual_D, actual_d = vesin_neighbors(system, cutoff)

    message = (
        f"Neighbors do not match between ASE and vesin for {system.name}, "
        f"transformed with {system.transform_summary}."
    )

    assert np.array_equal(actual_i, expected_i), message
    assert np.array_equal(actual_j, expected_j), message
    assert np.array_equal(actual_S, expected_S), message
    assert np.allclose(actual_D, expected_D), message
    assert np.allclose(actual_d, expected_d), message


def test_slab_slow():
    # This system was taking >1s due to an issue in the number of cells searched
    atoms = ase.io.read(f"{CURRENT_DIR}/data/slab.xyz")

    start = time.time()
    vesin.ase_neighbor_list("ijSD", atoms, cutoff=5.0)
    end = time.time()
    elsapsed_time = end - start

    # should be closer to 10ms in practice, but allow
    # for some leeway for debug builds & co.
    assert elsapsed_time < 0.01


def test_pairs_output():
    atoms = ase.io.read(f"{CURRENT_DIR}/data/diamond.xyz")

    calculator = NeighborList(cutoff=2.0, full_list=True)
    i, j, P = calculator.compute(
        points=atoms.positions, box=atoms.cell[:], periodic=True, quantities="ijP"
    )

    assert np.all(np.vstack([i, j]).T == P)


def test_array_like_inputs():
    calculator = NeighborList(cutoff=1.0, full_list=True)

    i, j, D, d = calculator.compute(
        points=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        box=[[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
        periodic=False,
        quantities="ijDd",
    )

    assert i.tolist() == [0, 1]
    assert j.tolist() == [1, 0]
    assert np.allclose(d, [0.5, 0.5])
    assert np.allclose(D, [[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]])


def test_ase_neighbor_list_integer_cutoff():
    atoms = ase.Atoms(
        positions=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        cell=2.0 * np.eye(3),
        pbc=False,
    )

    i, j = vesin.ase_neighbor_list("ij", atoms, cutoff=1)

    assert i.tolist() == [0, 1]
    assert j.tolist() == [1, 0]


def test_sorting():
    atoms = ase.io.read(f"{CURRENT_DIR}/data/diamond.xyz")

    calculator = NeighborList(cutoff=2.0, full_list=True, sorted=False)
    (unsorted_i,) = calculator.compute(
        points=atoms.positions, box=atoms.cell[:], periodic=True, quantities="i"
    )
    # on CPU, the output is always sorted, even if sorted=False is passed
    assert np.all(unsorted_i == np.sort(unsorted_i))

    calculator = NeighborList(cutoff=2.0, full_list=True, sorted=True)
    (sorted_i,) = calculator.compute(
        points=atoms.positions, box=atoms.cell[:], periodic=True, quantities="i"
    )
    assert np.all(sorted_i == np.sort(sorted_i))

    # https://github.com/Luthaf/vesin/issues/34
    atoms = ase.io.read(f"{CURRENT_DIR}/data/Cd2I4O12.xyz")
    calculator = NeighborList(cutoff=5.0, full_list=True, sorted=True)
    (sorted_i,) = calculator.compute(
        points=atoms.positions, box=atoms.cell[:], periodic=True, quantities="i"
    )
    assert np.all(sorted_i == np.sort(sorted_i))


@pytest.mark.parametrize("periodic", [True, False])
def test_unit_independent(periodic):
    # the same system expressed with a very small unit of length should give
    # the same neighbors
    atoms = ase.io.read(f"{CURRENT_DIR}/data/Cd2I4O12.xyz")
    cutoff = 5.0
    scale = 1e-9

    calculator = NeighborList(cutoff=cutoff, full_list=True, sorted=True)
    i, j, S, d = calculator.compute(
        points=atoms.positions, box=atoms.cell[:], periodic=periodic, quantities="ijSd"
    )

    calculator = NeighborList(cutoff=cutoff * scale, full_list=True, sorted=True)
    i_scaled, j_scaled, S_scaled, d_scaled = calculator.compute(
        points=atoms.positions * scale,
        box=atoms.cell[:] * scale,
        periodic=periodic,
        quantities="ijSd",
    )

    assert np.array_equal(i, i_scaled)
    assert np.array_equal(j, j_scaled)
    assert np.array_equal(S, S_scaled)
    assert np.allclose(d * scale, d_scaled)


def test_errors():
    points = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    box = np.zeros((3, 3))

    nl = NeighborList(cutoff=1.2, full_list=True)

    message = "the box matrix is not invertible"
    with pytest.raises(RuntimeError, match=message):
        nl.compute(points, box, periodic=True, quantities="ij")

    box = np.eye(3, 3)
    message = "cutoff must be a finite, positive number"
    with pytest.raises(RuntimeError, match=message):
        nl = NeighborList(cutoff=0.0, full_list=True)
        nl.compute(points, box, periodic=True, quantities="ij")

    with pytest.raises(RuntimeError, match=message):
        nl = NeighborList(cutoff=-12.0, full_list=True)
        nl.compute(points, box, periodic=True, quantities="ij")

    with pytest.raises(RuntimeError, match=message):
        nl = NeighborList(cutoff=float("inf"), full_list=True)
        nl.compute(points, box, periodic=True, quantities="ij")

    with pytest.raises(RuntimeError, match=message):
        nl = NeighborList(cutoff=float("nan"), full_list=True)
        nl.compute(points, box, periodic=True, quantities="ij")


def test_unknown_quantity():
    points = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    box = np.eye(3, 3)

    nl = NeighborList(cutoff=1.2, full_list=True)

    message = "unexpected character in `quantities`: x"
    with pytest.raises(ValueError, match=message):
        nl.compute(points, box, periodic=True, quantities="x")

    with pytest.raises(ValueError, match=message):
        nl.compute(points, box, periodic=True, quantities="ijx")


def test_cpu_brute_force_error():
    points = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], dtype=np.float64)
    box = np.eye(3, dtype=np.float64) * 10.0

    with pytest.raises(
        RuntimeError,
        match="only VesinAutoAlgorithm and VesinCellList are supported on CPU",
    ):
        nl = NeighborList(
            cutoff=1.0,
            full_list=False,
            algorithm="brute_force",
        )
        nl.compute(points, box, periodic=False, quantities="ij")


def test_invalid_n_threads():
    points = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    box = np.eye(3, 3)

    message = "n_threads must be zero or a positive integer"
    with pytest.raises(ValueError, match=message):
        nl = NeighborList(cutoff=1.2, full_list=True, n_threads=-1)
        nl.compute(points, box, periodic=True, quantities="ij")


@pytest.mark.parametrize(
    "periodic",
    list(itertools.product([False, True], repeat=3)),
)
def test_mixed_periodic(periodic):
    cutoff = 0.35
    # the box is not a cube to better test the periodic conditions
    box = np.eye(3, dtype=np.float64)[[2, 0, 1]] + 0.1 * np.random.normal(size=(3, 3))
    points = np.random.default_rng(0).random((100, 3))

    atoms = ase.Atoms(positions=points, cell=box, pbc=periodic)
    ase_i, ase_j, ase_S, ase_D, ase_d = ase.neighborlist.neighbor_list(
        "ijSDd", atoms, cutoff
    )

    calculator = NeighborList(cutoff=cutoff, full_list=True)
    vesin_i, vesin_j, vesin_S, vesin_D, vesin_d = calculator.compute(
        points, box, periodic, "ijSDd"
    )

    assert len(ase_i) == len(vesin_i)
    assert len(ase_j) == len(vesin_j)
    assert len(ase_S) == len(vesin_S)
    assert len(ase_D) == len(vesin_D)
    assert len(ase_d) == len(vesin_d)

    ase_ijS = np.concatenate(
        (ase_i.reshape(-1, 1), ase_j.reshape(-1, 1), ase_S), axis=1
    )

    vesin_ijS = np.concatenate(
        (
            vesin_i.astype(np.int64).reshape(-1, 1),
            vesin_j.astype(np.int64).reshape(-1, 1),
            vesin_S.astype(np.int64).reshape(-1, 3),
        ),
        axis=1,
    )
    assert vesin_ijS.dtype == np.int64

    ase_sort_indices = np.lexsort(np.flip(ase_ijS, axis=1).T)
    vesin_sort_indices = np.lexsort(np.flip(vesin_ijS, axis=1).T)

    assert np.array_equal(ase_ijS[ase_sort_indices], vesin_ijS[vesin_sort_indices])
    assert np.allclose(ase_D[ase_sort_indices], vesin_D[vesin_sort_indices])
    assert np.allclose(ase_d[ase_sort_indices], vesin_d[vesin_sort_indices])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_dtype(dtype):
    box = np.eye(3, dtype=dtype) * 3.0
    points = np.random.default_rng(0).random((100, 3), dtype=dtype) * 3.0

    calculator = NeighborList(cutoff=4, full_list=True)
    i, j, s, D, d = calculator.compute(points, box, True, "ijSDd")

    assert i.dtype == np.int64
    assert j.dtype == np.int64
    assert s.dtype == np.int32
    assert D.dtype == dtype
    assert d.dtype == dtype


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_copy(dtype):
    box = np.eye(3, dtype=dtype) * 3.0
    points = np.random.default_rng(0).random((100, 3), dtype=dtype) * 3.0
    quantities = "ijPSDd"

    calculator = NeighborList(cutoff=2, full_list=True)
    copied = calculator.compute(points, box, True, quantities, copy=True)
    expected = [array.copy() for array in copied]

    views_1 = calculator.compute(points, box, True, quantities, copy=False)
    views_2 = calculator.compute(points, box, True, quantities, copy=False)
    for name, a, b, c in zip(quantities, copied, views_1, views_2, strict=True):
        np.testing.assert_array_equal(a, b)
        assert not np.shares_memory(a, b)
        # float32 outputs have to be converted, and can not be views
        is_view = dtype == np.float64 or name not in "Dd"
        assert np.shares_memory(b, c) == is_view

    # running another calculation does not change the copied arrays
    calculator.compute(0.9 * points, box, True, quantities)
    for array, reference in zip(copied, expected, strict=True):
        np.testing.assert_array_equal(array, reference)


def test_inputs_memory_layout():
    """The inputs are used without a copy, unless their memory layout requires one"""
    box = np.array([[3.0, 0.0, 0.0], [0.5, 3.2, 0.0], [0.1, 0.3, 3.4]])
    points = np.random.default_rng(0).random((100, 3)) * 3.0
    quantities = "PSDd"

    calculator = NeighborList(cutoff=2, full_list=True)
    expected = calculator.compute(points, box, True, quantities)

    unaligned = np.zeros(100, dtype=[("type", np.int8), ("position", np.float64, 3)])
    unaligned["position"] = points
    assert not unaligned["position"].flags.aligned

    strided = np.zeros((200, 6))
    strided[::2, ::2] = points

    read_only = points.copy()
    read_only.flags.writeable = False

    for other_points, other_box in [
        (np.asfortranarray(points), np.asfortranarray(box)),
        (strided[::2, ::2], box),
        (unaligned["position"], box),
        (read_only, box),
        (points.astype(">f8"), box.astype(">f8")),
    ]:
        initial = other_points.copy()
        results = calculator.compute(other_points, other_box, True, quantities)
        for array, reference in zip(results, expected, strict=True):
            np.testing.assert_array_equal(array, reference)

        np.testing.assert_array_equal(other_points, initial)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_dtype_empty_neighbors(dtype):
    """Dtype must be preserved even when no pairs are found (n_pairs == 0)."""
    box = np.eye(3, dtype=dtype) * 10.0
    # Two points far apart with a tiny cutoff: guaranteed 0 neighbors
    points = np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]], dtype=dtype)

    calculator = NeighborList(cutoff=0.1, full_list=True)
    i, j, s, D, d = calculator.compute(points, box, False, "ijSDd")

    assert len(i) == 0
    assert D.dtype == dtype
    assert d.dtype == dtype


def test_integer_input_float_outputs():
    box = np.eye(3, dtype=np.int64) * 10
    points = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int64)

    calculator = NeighborList(cutoff=2, full_list=True)
    i, j, D, d = calculator.compute(points, box, False, "ijDd")

    assert i.dtype == np.int64
    assert j.dtype == np.int64
    assert D.dtype == np.float64
    assert d.dtype == np.float64
    assert np.allclose(d, [1.0, 1.0])
    assert np.allclose(D, [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])


def test_integer_input_empty_float_outputs():
    box = np.eye(3, dtype=np.int64) * 10
    points = np.array([[0, 0, 0], [5, 0, 0]], dtype=np.int64)

    calculator = NeighborList(cutoff=1, full_list=True)
    D, d = calculator.compute(points, box, False, "Dd")

    assert D.dtype == np.float64
    assert d.dtype == np.float64


def test_gigantic_cell():
    """Check that the code properly handles very large periodic cells"""
    cell = 1e7 * np.eye(3)

    np.random.seed(34)
    positions = np.random.randn(3000, 3) * 100

    calc = NeighborList(cutoff=8.0, full_list=True)

    (P,) = calc.compute(positions, cell, periodic=True, quantities="P")
    assert len(P) == 412


def test_all_negative_coordinates():
    points = np.array(
        [
            [3.87166034, 1.63896135, 22.14371739],
            [3.19075223, 1.6182371, 22.87858863],
            [5.01141342, 1.73904134, 20.79729257],
        ]
    )
    translated = points - 15.0
    assert np.all(translated[:, 0] < 0)
    assert np.all(translated[:, 1] < 0)

    box = np.zeros((3, 3), dtype=np.float64)

    expected_pairs = {
        (0, 1),
        (0, 2),
        (1, 0),
        (1, 2),
        (2, 0),
        (2, 1),
    }

    calculator = NeighborList(cutoff=8.0, full_list=True)

    original_i, original_j = calculator.compute(points, box, False, "ij")
    translated_i, translated_j = calculator.compute(translated, box, False, "ij")

    assert set(zip(original_i, original_j, strict=True)) == (expected_pairs)
    assert set(zip(translated_i, translated_j, strict=True)) == (expected_pairs)


def compare_nl_results(expected, actual, full_list=False):
    i, j, S = expected
    expected = set(
        zip(
            i.tolist(),
            j.tolist(),
            *[S[:, k].tolist() for k in range(3)],
            strict=True,
        )
    )

    i, j, S = actual
    actual = set(
        zip(
            i.tolist(),
            j.tolist(),
            *[S[:, k].tolist() for k in range(3)],
            strict=True,
        )
    )

    if not full_list:
        # Half-list pair ordering is not guaranteed to be stable
        expected = {canonical_half_pair(*pair) for pair in expected}
        actual = {canonical_half_pair(*pair) for pair in actual}

    if expected != actual:
        missing = expected - actual
        extra = actual - expected
        raise AssertionError(
            f"Neighbor list mismatch: {len(missing)} missing pairs, "
            f"{len(extra)} extra pairs.\n"
            f"Missing pairs: {missing}\n"
            f"Extra pairs: {extra}"
        )


@pytest.mark.parametrize("cutoff,full_list", [(3.0, True), (3.0, False), (1.5, True)])
def test_verlet_matches_direct(cutoff, full_list):
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    box = 10 * np.eye(3)

    nl_direct = NeighborList(cutoff=cutoff, full_list=full_list)
    direct = nl_direct.compute(points=points, box=box, periodic=True, quantities="ijS")

    nl = NeighborList(cutoff=cutoff, full_list=full_list, skin=1.5)
    verlet = nl.compute(points=points, box=box, periodic=True, quantities="ijS")

    compare_nl_results(direct, verlet, full_list=full_list)


def test_verlet_pair_gets_inside_cutoff():
    """
    Checking that a pair outside of the cutoff but inside the skin is included on the
    second call (first call builds the list, second should just filter it).
    """
    nl = NeighborList(cutoff=1.0, full_list=False, skin=0.5)
    box = 10.0 * np.eye(3)

    points = np.array([[0.0, 0.0, 0.0], [1.10, 0.0, 0.0]], dtype=np.float64)
    i, j = nl.compute(points, box, periodic=False, quantities="ij")
    assert len(i) == 0
    assert len(j) == 0

    points = np.array([[0.0, 0.0, 0.0], [0.95, 0.0, 0.0]], dtype=np.float64)
    i, j, d = nl.compute(points, box, periodic=False, quantities="ijd")

    assert i == [0]
    assert j == [1]
    assert d == [0.95]


def test_verlet_non_periodic():
    points = np.array(
        [
            [0.134, 1.282, 1.701],
            [-0.273, 1.026, -1.471],
            [1.922, -0.124, 1.900],
            [1.400, -0.464, 0.480],
            [0.149, 1.865, 0.635],
        ]
    )
    box = np.zeros((3, 3))

    nl_direct = NeighborList(cutoff=3.42, full_list=False)
    direct = nl_direct.compute(points=points, box=box, periodic=False, quantities="ijS")

    nl = NeighborList(cutoff=3.42, full_list=False, skin=0.5)
    verlet = nl.compute(points=points, box=box, periodic=False, quantities="ijS")

    compare_nl_results(direct, verlet)


def test_verlet_trajectory():
    """Over a pseudo-trajectory, Verlet output must match the direct calculation"""
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            [0.0, 0.0, 1.5],
        ]
    )
    box = 5.0 * np.eye(3)

    nl_direct = NeighborList(cutoff=3.0, full_list=False)
    skin = 0.5
    nl = NeighborList(cutoff=3.0, full_list=False, skin=skin)

    initial = points.copy()

    for _ in range(100):
        points += 0.1 * np.random.normal(size=points.shape)

        direct = nl_direct.compute(
            points=points, box=box, periodic=True, quantities="ijS"
        )
        verlet = nl.compute(points, box, periodic=True, quantities="ijS")

        compare_nl_results(direct, verlet)

    # Some points should have moved more than the skin distance over the trajectory
    assert np.any(np.linalg.norm(points - initial, axis=1) > skin)


def test_verlet_trajectory_changing_box():
    """Verlet output must match the direct calculation when the box deforms (NPT).

    Exercises the box-change rebuild path: anisotropic scaling + shear, with
    deformations large enough to sometimes exhaust the skin and force a rebuild.
    """
    rng = np.random.default_rng(0)
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            [0.0, 0.0, 1.5],
            [1.5, 1.5, 1.5],
        ]
    )
    base = 5.0 * np.eye(3)

    nl_direct = NeighborList(cutoff=3.0, full_list=False)
    nl = NeighborList(cutoff=3.0, full_list=False, skin=0.5)

    for _ in range(100):
        points += 0.05 * rng.normal(size=points.shape)
        # barostat-like deformation: triclinic box that scales and shears
        box = base + 0.3 * rng.normal(size=(3, 3))

        direct = nl_direct.compute(
            points=points, box=box, periodic=True, quantities="ijS"
        )
        verlet = nl.compute(points, box, periodic=True, quantities="ijS")

        compare_nl_results(direct, verlet)


def test_verlet_trajectory_changing_box_mixed_pbc():
    """2D-periodic slab: in-plane (periodic) box deformation must match direct.

    Guards against the box-change correction being skipped when only some
    directions are periodic.
    """
    rng = np.random.default_rng(0)
    points = rng.uniform(-2.0, 2.0, size=(8, 3))
    periodic = [True, True, False]

    nl_direct = NeighborList(cutoff=3.0, full_list=False)
    nl = NeighborList(cutoff=3.0, full_list=False, skin=0.5)

    for _ in range(100):
        points += 0.05 * rng.normal(size=points.shape)
        # deform only the in-plane (periodic) vectors, including shear
        box = np.diag([5.0, 5.0, 20.0])
        box[:2, :2] += 0.3 * rng.normal(size=(2, 2))

        direct = nl_direct.compute(
            points=points, box=box, periodic=periodic, quantities="ijS"
        )
        verlet = nl.compute(points, box, periodic=periodic, quantities="ijS")

        compare_nl_results(direct, verlet)


def test_pad_neighbors():
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 2.0],
            [-6.0, 0.0, 0.0],
            [-6.0, -2.0, 0.0],
            [-6.0, 0.0, -2.0],
        ]
    )
    box = np.diag([54.0, 54.0, 54.0])

    calculator = NeighborList(cutoff=2.1, full_list=True, padded_to=3)
    i, j, S, D, d = calculator.compute(points, box, True, "ijSDd")

    assert len(i) == 18
    assert len(j) == 18
    assert np.all(np.bincount(i, minlength=6) == 3)

    padding = j == -1
    assert np.sum(padding) == 10
    assert np.all(S[padding] == 0)
    assert np.all(D[padding] == 0.0)
    assert np.all(d[padding] == 0.0)


def test_pad_neighbors_errors():
    message = "`padded_to != None` requires `full_list = true`"
    with pytest.raises(ValueError, match=message):
        _ = NeighborList(cutoff=2.0, full_list=False, padded_to=1)

    message = "`padded_to` must be positive or None, got -1"
    with pytest.raises(ValueError, match=message):
        NeighborList(cutoff=1.0, full_list=True, padded_to=-1)

    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    )
    box = np.eye(3)

    nl = NeighborList(cutoff=1.5, full_list=True, padded_to=1)
    message = "point 0 has more neighbors than the requested `padded_to` (1)"
    with pytest.raises(RuntimeError, match=re.escape(message)):
        nl.compute(points, box, periodic=False)

    # the same calculator can still be used after an error
    i, j = nl.compute(points[:1], box, periodic=False)
    np.testing.assert_array_equal(i, [0])
    np.testing.assert_array_equal(j, [-1])


@pytest.mark.parametrize("full_list", [True, False])
def test_fixed_n_pairs(full_list):
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 2.0],
            [-6.0, 0.0, 0.0],
            [-6.0, -2.0, 0.0],
            [-6.0, 0.0, -2.0],
        ]
    )
    box = np.diag([54.0, 54.0, 54.0])

    calculator = NeighborList(
        cutoff=2.1, full_list=full_list, sorted=True, fixed_n_pairs=20
    )
    i, j, S, D, d = calculator.compute(points, box, True, "ijSDd")

    assert i.shape == (20,)
    assert j.shape == (20,)
    assert S.shape == (20, 3)
    assert D.shape == (20, 3)
    assert d.shape == (20,)

    # the actual pairs come first, followed by padding
    n_pairs = 8 if full_list else 4
    padding = j == -1
    assert not np.any(padding[:n_pairs])
    assert np.all(padding[n_pairs:])

    assert np.all(i[padding] == -1)
    assert np.all(S[padding] == 0)
    assert np.all(D[padding] == 0.0)
    assert np.all(d[padding] == 0.0)

    # actual pairs should match the calculation without padding
    reference = NeighborList(cutoff=2.1, full_list=full_list, sorted=True)
    ref_i, ref_j, ref_S, ref_D, ref_d = reference.compute(points, box, True, "ijSDd")

    np.testing.assert_array_equal(i[:n_pairs], ref_i)
    np.testing.assert_array_equal(j[:n_pairs], ref_j)
    np.testing.assert_array_equal(S[:n_pairs], ref_S)
    np.testing.assert_array_equal(D[:n_pairs], ref_D)
    np.testing.assert_array_equal(d[:n_pairs], ref_d)

    # exactly enough room for all pairs
    calculator = NeighborList(
        cutoff=2.1, full_list=full_list, sorted=True, fixed_n_pairs=n_pairs
    )
    i, j = calculator.compute(points, box, True, "ij")
    np.testing.assert_array_equal(i, ref_i)
    np.testing.assert_array_equal(j, ref_j)

    # no points at all, only padding
    i, j, S = calculator.compute(np.zeros((0, 3)), box, True, "ijS")
    np.testing.assert_array_equal(i, -np.ones(n_pairs))
    np.testing.assert_array_equal(j, -np.ones(n_pairs))
    np.testing.assert_array_equal(S, np.zeros((n_pairs, 3)))


def test_fixed_n_pairs_errors():
    message = "`fixed_n_pairs` must be positive or None, got 0"
    with pytest.raises(ValueError, match=message):
        NeighborList(cutoff=1.0, full_list=True, fixed_n_pairs=0)

    message = "`padded_to` and `fixed_n_pairs` can not be used together"
    with pytest.raises(ValueError, match=message):
        NeighborList(cutoff=1.0, full_list=True, padded_to=3, fixed_n_pairs=10)

    points = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    box = np.eye(3)

    nl = NeighborList(cutoff=1.5, full_list=True, fixed_n_pairs=4)
    message = (
        "the pre-allocated output arrays can hold 4 pairs, "
        "but this calculation needs 6 pairs"
    )
    with pytest.raises(RuntimeError, match=message):
        nl.compute(points, box, periodic=False)

    # the same calculator can still be used after an error
    i, j = nl.compute(points[:1], box, periodic=False)
    np.testing.assert_array_equal(i, [-1, -1, -1, -1])
    np.testing.assert_array_equal(j, [-1, -1, -1, -1])


def test_n_pairs():
    # each point has 2 neighbors, for 6 pairs in total
    points = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    box = np.eye(3)

    def check_n_pairs(n, expected):
        assert isinstance(n, np.ndarray)
        assert n.shape == ()
        assert n.dtype == np.int64
        assert n == expected

    # without padding
    nl = NeighborList(cutoff=1.5, full_list=True)
    i, n = nl.compute(points, box, False, "in")
    assert i.shape == (6,)
    check_n_pairs(n, 6)

    # with enough room for all pairs
    nl = NeighborList(cutoff=1.5, full_list=True, fixed_n_pairs=10)
    i, n = nl.compute(points, box, False, "in")
    assert i.shape == (10,)
    check_n_pairs(n, 6)

    nl = NeighborList(cutoff=1.5, full_list=True, padded_to=4)
    i, n = nl.compute(points, box, False, "in")
    assert i.shape == (12,)
    check_n_pairs(n, 12)

    # without enough room, the calculation does not fail and only returns padding
    nl = NeighborList(cutoff=1.5, full_list=True, fixed_n_pairs=4)
    P, S, D, d, n = nl.compute(points, box, False, "PSDdn")
    check_n_pairs(n, 6)
    np.testing.assert_array_equal(P, -np.ones((4, 2)))
    np.testing.assert_array_equal(S, np.zeros((4, 3)))
    np.testing.assert_array_equal(D, np.zeros((4, 3)))
    np.testing.assert_array_equal(d, np.zeros(4))

    # it still fails if the number of pairs is not requested
    message = (
        "the pre-allocated output arrays can hold 4 pairs, "
        "but this calculation needs 6 pairs"
    )
    with pytest.raises(RuntimeError, match=message):
        nl.compute(points, box, False, "P")

    nl = NeighborList(cutoff=1.5, full_list=True, padded_to=1)
    P, n = nl.compute(points, box, False, "Pn")
    check_n_pairs(n, 6)
    np.testing.assert_array_equal(P, -np.ones((3, 2)))

    # using `n` to get a large enough `padded_to`
    nl = NeighborList(cutoff=1.5, full_list=True, padded_to=int(n) // len(points))
    j, n = nl.compute(points, box, False, "jn")
    check_n_pairs(n, 6)
    assert np.all(j >= 0)


def test_padded_outputs_are_independent():
    # with padding, vesin writes directly in arrays allocated for each call
    points = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    box = np.eye(3)
    nl = NeighborList(cutoff=1.5, full_list=True, sorted=True, padded_to=4)

    P_1, d_1 = nl.compute(points, box, False, "Pd", copy=False)
    expected = d_1.copy()

    P_2, d_2 = nl.compute(1.05 * points, box, False, "Pd", copy=False)
    assert not np.shares_memory(P_1, P_2)
    assert not np.shares_memory(d_1, d_2)

    np.testing.assert_array_equal(d_1, expected)
    np.testing.assert_allclose(d_2, 1.05 * expected)

    # no points means no pairs
    P, d = nl.compute(np.zeros((0, 3)), box, False, "Pd")
    assert P.shape == (0, 2)
    assert d.shape == (0,)


@pytest.mark.parametrize("system", TEST_SYSTEMS, ids=[s.name for s in TEST_SYSTEMS])
@pytest.mark.parametrize("skin", [0.0, 0.5])
def test_padded_matches_unpadded(system, skin):
    cutoff = 5.0
    kwargs = {"points": system.points, "box": system.box, "periodic": system.periodic}

    unpadded = NeighborList(cutoff=cutoff, full_list=True, skin=skin)
    i, j, S, D, d = unpadded.compute(**kwargs, quantities="ijSDd")
    counts = np.bincount(i, minlength=len(system.points))

    if len(counts) == 0:
        padded_to = 3
    else:
        padded_to = int(counts.max()) + 3

    padded = NeighborList(cutoff=cutoff, full_list=True, skin=skin, padded_to=padded_to)
    # run twice to also go through the cached Verlet candidates
    for _ in range(2):
        pi, pj, pS, pD, pd = padded.compute(**kwargs, quantities="ijSDd")

        assert len(pi) == len(system.points) * padded_to
        assert np.all(pi == np.repeat(np.arange(len(system.points)), padded_to))

        padding = pj == -1
        assert np.all(
            np.bincount(pi[padding], minlength=len(counts)) == padded_to - counts
        )
        assert np.all(pS[padding] == 0)
        assert np.all(pD[padding] == 0.0)
        assert np.all(pd[padding] == 0.0)

        real = ~padding
        expected = sort_neighbors(i, j, S, D, d)
        actual = sort_neighbors(pi[real], pj[real], pS[real], pD[real], pd[real])
        for e, a in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(e, a)
