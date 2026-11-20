"""Value-level checks of chemistry, patch partition and atom correspondence."""

import dataclasses
import math
import warnings

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pretrain.config import PretrainConfig, SurfaceConfig
from pretrain.data.graph import AtomicGraph
from pretrain.surface.chemistry import (
    HYDROPATHY_SCALE,
    KYTE_DOOLITTLE,
    covalent_free_directions,
    point_chemistry,
    residue_hydropathy,
)
from pretrain.surface.correspond import atom_neighborhoods
from pretrain.surface.generate import Surface
from pretrain.surface.patches import build_patches, farthest_point_sample, morton_code

# --------------------------------------------------------------------------------------
# chemistry
# --------------------------------------------------------------------------------------


def toy_graph() -> AtomicGraph:
    """A two-residue chain: a glycine-like N-CA-C-O and an isoleucine-like pair.

    Residue 0 is polar-rich so the hydrogen-bond term is exercised; residue 1 is the
    most hydrophobic residue in the scale, so hydropathy is unambiguous.
    """
    positions = np.array(
        [[0.0, 0, 0], [1.5, 0, 0], [3.0, 0, 0], [4.0, 0, 0], [6.0, 0, 0], [7.5, 0, 0]],
        dtype=np.float32,
    )
    # N-CA, CA-C, C-O, C-N(next), N-CA  : a simple covalent backbone.
    bonds = [(0, 1), (1, 2), (2, 3), (2, 4), (4, 5)]
    edges = [pair for i, j in bonds for pair in ((i, j), (j, i))]
    edge_index = np.asarray(edges, dtype=np.int32).T
    return AtomicGraph(
        chain_id="toy:A",
        positions=positions,
        atomic_numbers=np.array([7, 6, 6, 8, 7, 6], dtype=np.int16),
        atom_names=np.array(["N", "CA", "C", "O", "N", "CA"]),
        atom_to_residue=np.array([0, 0, 0, 0, 1, 1], dtype=np.int32),
        formal_charge=np.zeros(6, dtype=np.int8),
        aromatic=np.zeros(6, dtype=bool),
        edge_index=edge_index,
        edge_type=np.zeros(edge_index.shape[1], dtype=np.int8),
        bond_order=np.ones(edge_index.shape[1], dtype=np.float32),
        edge_distance=np.linalg.norm(
            positions[edge_index[0]] - positions[edge_index[1]], axis=1
        ).astype(np.float32),
        residue_one_letter=("G", "I"),
        residue_chain_id=("A", "A"),
        residue_sequence_index=np.array([0, 1], dtype=np.int32),
        heavy_complete=np.ones(2, dtype=bool),
        backbone_complete=np.ones(2, dtype=bool),
    )


def test_hydropathy_is_the_kyte_doolittle_scale_over_four_point_five():
    """Isoleucine is the most hydrophobic (+1) and arginine the most hydrophilic (-1)."""
    values = residue_hydropathy(("I", "R", "G"))
    np.testing.assert_allclose(values, [4.5 / 4.5, -4.5 / 4.5, -0.4 / 4.5])
    assert values.max() <= 1.0 and values.min() >= -1.0
    assert max(abs(v) for v in KYTE_DOOLITTLE.values()) == HYDROPATHY_SCALE


def test_hydropathy_rejects_an_untabulated_residue_code():
    """An unknown code must raise, not score as neutral."""
    with pytest.raises(ValueError, match="Kyte-Doolittle"):
        residue_hydropathy(("G", "Z"))


def test_free_direction_points_away_from_covalent_neighbours():
    """A terminal atom's free direction is the unit vector away from its one neighbour."""
    graph = toy_graph()
    directions, valid = covalent_free_directions(graph)

    # Atom 0 (N) bonds only to atom 1 at +x, so its free direction is -x.
    np.testing.assert_allclose(directions[0], [-1.0, 0.0, 0.0], atol=1e-12)
    # Atom 3 (O) bonds only to atom 2 at -x, so its free direction is +x.
    np.testing.assert_allclose(directions[3], [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(directions[valid], axis=1), 1.0, atol=1e-12)


def test_free_direction_is_undefined_for_a_symmetric_atom():
    """An atom at the exact centroid of its neighbours has no free direction.

    Atom 1 sits at x = 1.5, midway between its only neighbours at x = 0 and x = 3, so the
    construction is degenerate. It must be reported invalid rather than given an
    arbitrary direction; a polar atom in that state scores zero hydrogen bonding.
    """
    graph = toy_graph()
    directions, valid = covalent_free_directions(graph)
    assert not valid[1]
    np.testing.assert_array_equal(directions[1], np.zeros(3))
    assert valid[[0, 2, 3, 4, 5]].all()


def test_hydrogen_bond_sign_and_angular_falloff_are_exact():
    """Donors score +1 and acceptors -1 head-on, decaying as a Gaussian in the angle."""
    graph = toy_graph()
    config = SurfaceConfig()
    gamma = math.radians(config.hbond_sigma_degrees)

    # Three probes on atom 3 (oxygen, acceptor, free direction +x): head-on, 45 deg, 90 deg.
    offsets = np.array(
        [[1.0, 0.0, 0.0], [math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0], [0.0, 1.0, 0.0]]
    )
    points = (graph.positions[3] + offsets).astype(np.float32)
    surface = Surface(
        points=points,
        normals=np.tile([1.0, 0.0, 0.0], (3, 1)).astype(np.float32),
        curvature=np.zeros(3, dtype=np.float32),
        point_to_atom=np.array([3, 3, 3], dtype=np.int32),
    )
    chemistry = point_chemistry(graph, surface, config)

    expected = [
        -1.0,
        -math.exp(-((math.pi / 4) ** 2) / (2 * gamma**2)),
        -math.exp(-((math.pi / 2) ** 2) / (2 * gamma**2)),
    ]
    np.testing.assert_allclose(chemistry[:, 1], expected, atol=1e-6)
    # All three probes sit nearest atom 3, which belongs to glycine.
    np.testing.assert_allclose(chemistry[:, 0], KYTE_DOOLITTLE["G"] / HYDROPATHY_SCALE)


def test_nitrogen_donates_and_carbon_is_apolar():
    """The sign is set by element: nitrogen +, oxygen -, everything else exactly zero."""
    graph = toy_graph()
    config = SurfaceConfig()
    # Probe head-on along each atom's free direction.
    directions, _ = covalent_free_directions(graph)
    points = (graph.positions + directions).astype(np.float32)
    surface = Surface(
        points=points,
        normals=directions.astype(np.float32),
        curvature=np.zeros(len(points), dtype=np.float32),
        point_to_atom=np.arange(len(points), dtype=np.int32),
    )
    hbond = point_chemistry(graph, surface, config)[:, 1]
    np.testing.assert_allclose(hbond[[0, 4]], 1.0, atol=1e-6)  # the two nitrogens
    np.testing.assert_allclose(hbond[3], -1.0, atol=1e-6)  # the oxygen
    np.testing.assert_allclose(hbond[[1, 2, 5]], 0.0, atol=1e-12)  # carbons


def test_chemistry_stays_inside_the_unit_range_on_random_probes():
    """Both channels must remain within [-1, 1] for arbitrary probe placements."""
    graph = toy_graph()
    rng = np.random.default_rng(5)
    points = rng.normal(scale=4.0, size=(64, 3)).astype(np.float32)
    surface = Surface(
        points=points,
        normals=np.tile([0.0, 0.0, 1.0], (64, 1)).astype(np.float32),
        curvature=np.zeros(64, dtype=np.float32),
        point_to_atom=rng.integers(0, graph.n_atoms, size=64).astype(np.int32),
    )
    chemistry = point_chemistry(graph, surface, SurfaceConfig())
    assert chemistry.shape == (64, 2)
    assert np.abs(chemistry).max() <= 1.0


# --------------------------------------------------------------------------------------
# patches
# --------------------------------------------------------------------------------------


def test_farthest_point_sampling_picks_the_extremes_first():
    """From a collinear set the sweep must alternate to the most distant remaining point."""
    points = np.array([[0.0, 0, 0], [1.0, 0, 0], [5.0, 0, 0], [10.0, 0, 0]])
    assert farthest_point_sample(points, 3).tolist() == [0, 3, 2]


def test_farthest_point_sampling_maximises_the_minimum_spacing():
    """Sampled centres must be better spread than an arbitrary prefix of the cloud."""
    rng = np.random.default_rng(9)
    points = rng.uniform(0.0, 10.0, size=(400, 3))
    chosen = points[farthest_point_sample(points, 24)]
    prefix = points[:24]

    def closest(group):
        gaps = np.linalg.norm(group[:, None, :] - group[None, :, :], axis=2)
        np.fill_diagonal(gaps, np.inf)
        return gaps.min()

    assert closest(chosen) > closest(prefix)


def test_morton_code_orders_neighbours_together():
    """Points in the same corner of the cube must receive adjacent codes."""
    clustered = np.array([[0.0, 0, 0], [0.01, 0, 0], [9.0, 9, 9], [8.99, 9, 9]])
    order = np.argsort(morton_code(clustered))
    assert set(order[:2].tolist()) == {0, 1}
    assert set(order[2:].tolist()) == {2, 3}


def test_morton_code_is_translation_invariant():
    """Shifting the whole cloud must not change the ordering."""
    rng = np.random.default_rng(11)
    points = rng.uniform(size=(50, 3)) * 7.0
    shifted = points + np.array([100.0, -40.0, 3.5])
    np.testing.assert_array_equal(np.argsort(morton_code(points)), np.argsort(morton_code(shifted)))


def test_build_patches_shapes_and_membership():
    """Patch count follows the downsample ratio and members are genuine near neighbours."""
    rng = np.random.default_rng(13)
    points = rng.uniform(0.0, 12.0, size=(500, 3)).astype(np.float32)
    config = PretrainConfig(downsample_ratio=0.1, patch_size=8)
    patches = build_patches(points, config)

    assert patches.n_patches == 50
    assert patches.member_index.shape == (50, 8)
    # Each patch's own centre is its nearest member.
    for row in range(patches.n_patches):
        assert patches.center_index[row] in patches.member_index[row]
    # Members really are the Kp nearest points to the centre.
    for row in (0, 17, 49):
        distances = np.linalg.norm(points - patches.centers[row], axis=1)
        expected = set(np.argsort(distances)[:8].tolist())
        assert set(patches.member_index[row].tolist()) == expected


def test_build_patches_orders_rows_by_morton_code():
    """The returned rows must already be in space-filling-curve order."""
    rng = np.random.default_rng(17)
    points = rng.uniform(0.0, 9.0, size=(300, 3)).astype(np.float32)
    patches = build_patches(points, PretrainConfig(downsample_ratio=0.2, patch_size=4))
    codes = morton_code(patches.centers.astype(np.float64))
    assert np.all(np.diff(codes) >= 0)


def test_build_patches_warns_when_the_cloud_is_smaller_than_a_patch():
    """An under-filled patch is surfaced, never silently padded."""
    points = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]], dtype=np.float32)
    config = PretrainConfig(downsample_ratio=1.0, patch_size=8)
    with pytest.warns(UserWarning, match="fewer than patch_size"):
        patches = build_patches(points, config)
    assert patches.member_index.shape == (3, 8)


def test_build_patches_rejects_an_empty_cloud():
    """An empty surface must raise rather than return zero patches."""
    with pytest.raises(ValueError, match="empty cloud"):
        build_patches(np.zeros((0, 3), dtype=np.float32), PretrainConfig())


# --------------------------------------------------------------------------------------
# correspondence
# --------------------------------------------------------------------------------------


def test_correspondence_returns_exactly_the_atoms_under_a_known_patch():
    """The specification's oracle: a toy with atoms under one patch returns just those.

    Atoms sit at x = 0, 1, 2 and at x = 50, 51. With a 5 A region, the patch at the
    origin must own exactly atoms 0, 1, 2 and the far patch exactly atoms 3, 4.
    """
    positions = np.array(
        [[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0], [50.0, 0, 0], [51.0, 0, 0]], dtype=np.float32
    )
    centers = np.array([[0.0, 0, 0], [50.5, 0, 0]], dtype=np.float32)
    config = PretrainConfig(atom_region_radius=5.0)
    correspondence = atom_neighborhoods(centers, positions, config)

    assert correspondence.counts.tolist() == [3, 2]
    first = correspondence.atom_index[correspondence.patch_index == 0]
    second = correspondence.atom_index[correspondence.patch_index == 1]
    assert first.tolist() == [0, 1, 2]
    assert second.tolist() == [3, 4]


def test_correspondence_boundary_is_inclusive():
    """An atom exactly at the region radius belongs to the patch."""
    positions = np.array([[8.0, 0, 0], [8.001, 0, 0]], dtype=np.float32)
    centers = np.zeros((1, 3), dtype=np.float32)
    correspondence = atom_neighborhoods(centers, positions, PretrainConfig())
    assert correspondence.counts.tolist() == [1]
    assert correspondence.atom_index.tolist() == [0]


def test_correspondence_warns_about_an_empty_region():
    """A patch with no atom nearby is reported rather than silently dropped."""
    positions = np.array([[100.0, 0, 0]], dtype=np.float32)
    centers = np.zeros((1, 3), dtype=np.float32)
    with pytest.warns(UserWarning, match="no atom within"):
        correspondence = atom_neighborhoods(centers, positions, PretrainConfig())
    assert correspondence.counts.tolist() == [0]
    assert correspondence.atom_index.size == 0


def test_correspondence_counts_match_a_brute_force_sweep():
    """Membership must agree exactly with a dense distance computation."""
    rng = np.random.default_rng(23)
    positions = rng.normal(scale=6.0, size=(200, 3)).astype(np.float32)
    centers = rng.normal(scale=6.0, size=(15, 3)).astype(np.float32)
    config = PretrainConfig(atom_region_radius=4.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        correspondence = atom_neighborhoods(centers, positions, config)

    dense = np.linalg.norm(centers[:, None, :] - positions[None, :, :], axis=2) <= 4.0
    np.testing.assert_array_equal(correspondence.counts, dense.sum(axis=1))
    for row in range(len(centers)):
        got = correspondence.atom_index[correspondence.patch_index == row]
        np.testing.assert_array_equal(np.sort(got), np.flatnonzero(dense[row]))


def test_correspondence_validate_catches_inconsistent_counts():
    """The guard rejects a membership list that disagrees with its counts."""
    from pretrain.surface.correspond import Correspondence

    broken = Correspondence(
        patch_index=np.array([0, 0], dtype=np.int32),
        atom_index=np.array([0, 1], dtype=np.int32),
        counts=np.array([3], dtype=np.int32),
    )
    with pytest.raises(ValueError, match="counts must sum"):
        broken.validate(1, 2)


def test_patch_centres_have_regions_on_a_realistic_cluster():
    """On a protein-like cluster every patch must own atoms, with no warning raised."""
    rng = np.random.default_rng(29)
    positions = rng.normal(scale=5.0, size=(400, 3)).astype(np.float32)
    numbers = rng.choice([6, 7, 8], size=400).astype(np.int16)
    from pretrain.surface.generate import generate_surface

    surface = generate_surface(
        positions, numbers, dataclasses.replace(SurfaceConfig(), points_per_atom=10), seed=37
    )
    patches = build_patches(surface.points, PretrainConfig())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        correspondence = atom_neighborhoods(patches.centers, positions, PretrainConfig())
    assert int(correspondence.counts.min()) > 0


def _sphere_cloud(n: int = 3000, seed: int = 0) -> np.ndarray:
    """A closed surface with no preferred direction, so coverage is easy to reason about."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    return (12.0 * v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def test_patch_count_is_capped_and_the_cap_is_announced():
    """A chain past the ceiling must be capped, and must say so naming the chain."""
    points = _sphere_cloud()
    config = dataclasses.replace(PretrainConfig(), downsample_ratio=1.0, max_patches=128)
    with pytest.warns(UserWarning, match="capped at 128"):
        patches = build_patches(points, config, label="9xyz:A")
    assert patches.n_patches == 128

    uncapped = dataclasses.replace(config, max_patches=10_000)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert build_patches(points, uncapped).n_patches == len(points)


def test_capped_centres_are_the_prefix_of_the_uncapped_sampling():
    """The cap must coarsen the whole surface, never crop part of it.

    Farthest-point sampling is greedy, so the first ``n`` centres of a longer run are
    exactly the centres a run of length ``n`` produces. That property is the entire
    justification for capping: coverage degrades uniformly instead of a region being
    dropped. Asserted on the centre indices themselves, not on a proxy.
    """
    points = _sphere_cloud()
    base = dataclasses.replace(PretrainConfig(), downsample_ratio=1.0, max_patches=512)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = build_patches(points, base)
        half = build_patches(points, dataclasses.replace(base, max_patches=128))

    # Morton ordering permutes rows, so compare the centre index sets, not row order.
    assert set(half.center_index.tolist()) <= set(full.center_index.tolist())

    # Coverage stays global: every surface point keeps a centre nearby, just farther.
    radius_full = cKDTree(points[full.center_index]).query(points)[0].max()
    radius_half = cKDTree(points[half.center_index]).query(points)[0].max()
    assert radius_half > radius_full
    assert radius_half < 4.0 * radius_full


def test_capping_bounds_the_attention_memory_it_exists_to_bound():
    """The cap must hold for a cloud of any size, which is what keeps memory finite."""
    config = dataclasses.replace(PretrainConfig(), downsample_ratio=0.2, max_patches=64)
    for n in (1000, 4000, 16000):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert build_patches(_sphere_cloud(n, seed=n), config).n_patches == 64


def test_farthest_point_matches_reference_on_ties_and_large_cloud():
    rng = np.random.default_rng(7)
    for points in (rng.integers(-3, 4, size=(120, 3)), rng.normal(size=(2000, 3))):
        points = points.astype(np.float64)
        distance = np.linalg.norm(points - points[0], axis=1)
        expected = [0]
        for _ in range(127 if len(points) > 127 else 100):
            pick = int(np.argmax(distance))
            expected.append(pick)
            distance = np.minimum(distance, np.linalg.norm(points - points[pick], axis=1))
        np.testing.assert_array_equal(farthest_point_sample(points, len(expected)), expected)
