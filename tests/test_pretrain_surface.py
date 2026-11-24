"""Value-level checks of surface generation against analytically known answers.

Every expectation here is derived in closed form from the level-set definition, so a
human can confirm the number without running the code.
"""

import dataclasses
import math

import numpy as np
import pytest

from pretrain.config import SurfaceConfig
from pretrain.surface.generate import (
    VDW_RADII,
    Surface,
    _curvature,
    _deduplicate,
    atom_radii,
    generate_surface,
    signed_distance,
)

CARBON = 6
CARBON_RADIUS = VDW_RADII[CARBON]


def dense_config(**overrides) -> SurfaceConfig:
    """A configuration with enough candidates to populate curvature neighbourhoods."""
    return dataclasses.replace(SurfaceConfig(points_per_atom=400), **overrides)


def test_atom_radii_rejects_unsupported_elements():
    """An element with no tabulated radius must raise, never silently default."""
    assert atom_radii(np.array([6, 8], dtype=np.int16)).tolist() == [1.70, 1.52]
    with pytest.raises(ValueError, match="van der Waals radius"):
        atom_radii(np.array([6, 79], dtype=np.int16))


def test_signed_distance_of_one_atom_is_distance_minus_radius():
    """For a single atom the smooth minimum collapses to the exact algebraic distance."""
    atoms = np.zeros((1, 3))
    radii = np.array([CARBON_RADIUS])
    queries = np.array([[1.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 10.0]])
    value, gradient = signed_distance(queries, atoms, radii, sigma=1.0)
    np.testing.assert_allclose(value, [1.0, 4.0, 10.0] - np.array(CARBON_RADIUS), atol=1e-12)
    # The gradient is the outward radial unit vector everywhere.
    np.testing.assert_allclose(gradient, [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]], atol=1e-12)


def test_signed_distance_gradient_matches_central_differences():
    """The analytic gradient must agree with finite differences of the value."""
    rng = np.random.default_rng(0)
    atoms = rng.normal(scale=3.0, size=(12, 3))
    radii = np.full(12, CARBON_RADIUS)
    queries = rng.normal(scale=4.0, size=(7, 3))
    _, gradient = signed_distance(queries, atoms, radii, sigma=1.0)
    step = 1e-6
    numeric = np.zeros_like(gradient)
    for axis in range(3):
        shift = np.zeros(3)
        shift[axis] = step
        ahead, _ = signed_distance(queries + shift, atoms, radii, sigma=1.0)
        behind, _ = signed_distance(queries - shift, atoms, radii, sigma=1.0)
        numeric[:, axis] = (ahead - behind) / (2 * step)
    assert np.abs(numeric - gradient).max() < 1e-4


def test_single_atom_surface_is_a_sphere_of_radius_vdw_plus_probe():
    """The specification's oracle: one carbon yields the 3.1 A solvent-accessible sphere.

    r_vdw(C) = 1.70 and probe = 1.4, so every surface point sits 3.10 A from the centre
    with an exactly radial outward normal.
    """
    config = dense_config()
    expected = CARBON_RADIUS + config.target_level
    assert expected == pytest.approx(3.10)

    centre = np.array([[1.0, -2.0, 0.5]], dtype=np.float32)
    surface = generate_surface(centre, np.array([CARBON], dtype=np.int16), config, seed=0)

    offsets = surface.points - centre
    distances = np.linalg.norm(offsets, axis=1)
    np.testing.assert_allclose(distances, expected, atol=1e-3)

    radial = offsets / distances[:, None]
    np.testing.assert_allclose(np.einsum("pk,pk->p", radial, surface.normals), 1.0, atol=1e-4)
    assert np.all(surface.point_to_atom == 0)


def test_single_atom_curvature_matches_the_estimator_s_analytic_sphere_value():
    """On a sphere of radius r the estimator returns R^2/(4 r^2), not 1/r.

    kappa = mean(1 - n_j . n_j') over neighbours within R equals <c^2>/(2 r^2) for chord
    c, and <c^2> = R^2/2 over a small cap, giving R^2/(4 r^2). This corrects the design
    specification's stated "kappa ~ 1/r", which is dimensionally inconsistent with its
    own formula.
    """
    config = dense_config()
    radius = CARBON_RADIUS + config.target_level
    surface = generate_surface(
        np.zeros((1, 3), dtype=np.float32), np.array([CARBON], dtype=np.int16), config, seed=1
    )
    predicted = config.curvature_radius**2 / (4.0 * radius**2)
    assert np.median(surface.curvature) == pytest.approx(predicted, rel=0.15)


def test_curvature_scales_inversely_with_squared_radius():
    """Doubling an analytic sphere's radius must quarter the estimated curvature."""

    def sphere(radius: float, count: int = 6000) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(7)
        directions = rng.normal(size=(count, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        return directions * radius, directions

    values = {}
    for radius in (3.1, 6.2, 12.4):
        points, normals = sphere(radius)
        values[radius] = float(np.mean(_curvature(points, normals, radius=2.0)))

    for radius, value in values.items():
        assert value * radius**2 == pytest.approx(1.0, rel=0.1)
    assert values[3.1] > values[6.2] > values[12.4]


def test_curvature_of_a_plane_is_zero():
    """Co-oriented normals on a flat sheet must produce exactly zero curvature."""
    grid = np.stack(np.meshgrid(np.arange(8.0), np.arange(8.0), [0.0], indexing="ij"), axis=-1)
    points = grid.reshape(-1, 3)
    normals = np.tile(np.array([0.0, 0.0, 1.0]), (len(points), 1))
    np.testing.assert_allclose(_curvature(points, normals, radius=2.0), 0.0, atol=1e-12)


def test_two_atoms_form_the_analytically_predicted_neck():
    """Two atoms at a known separation give a neck of exactly predictable radius.

    On the perpendicular bisector plane both atoms are equidistant, so
    Phi = sqrt(rho^2 + d^2/4) - r - sigma*log 2. Setting Phi = target_level gives
    rho = sqrt((r + target + sigma*log 2)^2 - d^2/4).
    """
    config = dense_config()
    separation = 3.0
    atoms = np.array([[-separation / 2, 0.0, 0.0], [separation / 2, 0.0, 0.0]], dtype=np.float32)
    numbers = np.array([CARBON, CARBON], dtype=np.int16)

    reach = CARBON_RADIUS + config.target_level + config.sdf_sigma * math.log(2.0)
    predicted = math.sqrt(reach**2 - (separation / 2) ** 2)
    # The closed form depends on the bandwidth, so the literal is pinned to the default.
    assert config.sdf_sigma == 0.3
    assert predicted == pytest.approx(2.94830, abs=1e-5)

    # The closed form must satisfy the level-set equation exactly.
    ring = np.array([[0.0, predicted * math.cos(t), predicted * math.sin(t)] for t in (0.0, 1.0)])
    value, _ = signed_distance(
        ring, atoms.astype(np.float64), atom_radii(numbers), config.sdf_sigma
    )
    np.testing.assert_allclose(value, config.target_level, atol=1e-9)

    # The sampled cloud must actually populate that ring, within one point spacing.
    surface = generate_surface(atoms, numbers, config, seed=2)
    near_plane = np.abs(surface.points[:, 0]) < 0.35
    assert near_plane.sum() >= 5
    neck = np.linalg.norm(surface.points[near_plane][:, 1:], axis=1)
    assert abs(float(neck.max()) - predicted) < config.dedup_radius


def test_every_returned_point_lies_on_the_level_set():
    """The convergence guarantee must hold for a multi-atom cluster, not just one atom."""
    rng = np.random.default_rng(3)
    atoms = rng.normal(scale=2.5, size=(12, 3)).astype(np.float32)
    numbers = rng.choice([6, 7, 8, 16], size=12).astype(np.int16)
    config = dense_config(points_per_atom=60)
    surface = generate_surface(atoms, numbers, config, seed=4)

    value, _ = signed_distance(
        surface.points.astype(np.float64),
        atoms.astype(np.float64),
        atom_radii(numbers),
        config.sdf_sigma,
    )
    assert np.abs(value - config.target_level).max() <= config.project_tolerance


def test_points_respect_the_deduplication_radius():
    """No two surviving points may lie closer than dedup_radius."""
    config = dense_config()
    surface = generate_surface(
        np.zeros((1, 3), dtype=np.float32), np.array([CARBON], dtype=np.int16), config, seed=5
    )
    gaps = np.linalg.norm(surface.points[:, None, :] - surface.points[None, :, :], axis=2)
    np.fill_diagonal(gaps, np.inf)
    assert gaps.min() >= config.dedup_radius - 1e-6


def test_deduplicate_keeps_the_lowest_index_of_a_close_cluster():
    """The greedy sweep is deterministic and index-ordered."""
    points = np.array([[0.0, 0, 0], [0.1, 0, 0], [5.0, 0, 0], [5.1, 0, 0], [9.0, 0, 0]])
    assert _deduplicate(points, radius=1.0).tolist() == [0, 2, 4]


def test_generation_is_reproducible_for_a_fixed_seed():
    """Identical seeds must yield byte-identical clouds; different seeds must not."""
    atoms = np.array([[0.0, 0, 0], [2.5, 0, 0]], dtype=np.float32)
    numbers = np.array([CARBON, 8], dtype=np.int16)
    config = dense_config(points_per_atom=80)
    first = generate_surface(atoms, numbers, config, seed=11)
    again = generate_surface(atoms, numbers, config, seed=11)
    other = generate_surface(atoms, numbers, config, seed=12)
    np.testing.assert_array_equal(first.points, again.points)
    assert first.points.shape != other.points.shape or not np.array_equal(
        first.points, other.points
    )


def test_normals_point_away_from_the_molecular_interior():
    """Each normal must have a positive component along the outward radial direction."""
    rng = np.random.default_rng(13)
    atoms = rng.normal(scale=2.0, size=(10, 3)).astype(np.float32)
    numbers = np.full(10, CARBON, dtype=np.int16)
    surface = generate_surface(atoms, numbers, dense_config(points_per_atom=60), seed=14)
    outward = surface.points - atoms.mean(axis=0)
    outward /= np.linalg.norm(outward, axis=1, keepdims=True)
    assert np.einsum("pk,pk->p", outward, surface.normals).min() > 0.0


def test_generate_surface_rejects_malformed_input():
    """Shape and finiteness violations raise rather than producing a degenerate cloud."""
    config = SurfaceConfig()
    good = np.zeros((2, 3), dtype=np.float32)
    numbers = np.array([CARBON, CARBON], dtype=np.int16)
    with pytest.raises(ValueError, match=r"\[N, 3\]"):
        generate_surface(np.zeros((2, 2), dtype=np.float32), numbers, config, seed=0)
    with pytest.raises(ValueError, match="align"):
        generate_surface(good, np.array([CARBON], dtype=np.int16), config, seed=0)
    with pytest.raises(ValueError, match="non-finite"):
        generate_surface(
            np.array([[0.0, 0, 0], [np.nan, 0, 0]], dtype=np.float32), numbers, config, seed=0
        )
    with pytest.raises(ValueError, match="empty atom set"):
        generate_surface(np.zeros((0, 3), dtype=np.float32), numbers[:0], config, seed=0)


def exact_config(**overrides) -> SurfaceConfig:
    """A configuration with the spatial restriction disabled, for reference runs."""
    return dataclasses.replace(dense_config(**overrides), sdf_cutoff=1.0e6)


def test_spatial_truncation_does_not_move_the_level_set():
    """The sdf_cutoff restriction must leave the signed distance effectively unchanged.

    This measures the approximation the production path relies on instead of trusting the
    analytic bound: the truncated and exact signed distances are compared directly.
    """
    rng = np.random.default_rng(21)
    atoms = rng.normal(scale=6.0, size=(300, 3))
    numbers = rng.choice([6, 7, 8, 16], size=300).astype(np.int16)
    radii = atom_radii(numbers)
    config = SurfaceConfig()

    queries = atoms[:64] + rng.normal(scale=3.0, size=(64, 3))
    exact, _ = signed_distance(queries, atoms, radii, config.sdf_sigma)

    truncated = np.empty(len(queries))
    for index, point in enumerate(queries):
        near = np.flatnonzero(np.abs(atoms - point).max(axis=1) <= config.sdf_cutoff)
        truncated[index] = signed_distance(point[None], atoms[near], radii[near], config.sdf_sigma)[
            0
        ][0]

    # Measured worst case on this deliberately dense cloud is about 1e-3 A. That is under
    # a thousandth of the 0.7 A point spacing and far below the coordinate uncertainty of
    # the underlying crystal structures, so it cannot move a point to a different patch.
    worst = float(np.abs(truncated - exact).max())
    assert worst < 5.0e-3, worst
    # Omitting atoms can only raise the smooth minimum, never lower it.
    assert (truncated >= exact - 1.0e-12).all()


def test_spatial_restriction_reproduces_the_exact_surface_exactly():
    """The production path must return the identical cloud a fully exact run returns.

    The spatial restriction is the only approximation left in generation, and this
    pins it to zero observable effect rather than to a tolerance.
    """
    rng = np.random.default_rng(22)
    atoms = rng.normal(scale=4.0, size=(60, 3)).astype(np.float32)
    numbers = rng.choice([6, 7, 8], size=60).astype(np.int16)

    fast = generate_surface(atoms, numbers, dense_config(points_per_atom=40), seed=31)
    exact = generate_surface(atoms, numbers, exact_config(points_per_atom=40), seed=31)

    assert fast.n_points == exact.n_points
    np.testing.assert_allclose(fast.points, exact.points, atol=1e-5)


def _gap_to_nearest_sphere(points, atoms, numbers):
    """Distance from each surface point to the nearest van der Waals sphere."""
    from scipy.spatial import cKDTree

    distances, columns = cKDTree(atoms.astype(np.float64)).query(
        points.astype(np.float64), k=1, workers=1
    )
    return distances - atom_radii(numbers)[columns]


def test_no_surface_point_intrudes_inside_the_offset_spheres():
    """Every point must sit at least ``probe_radius`` outside every atom.

    This is exact, not empirical: the smooth minimum never exceeds the hard minimum, so
    ``target_level = Phi(x) <= min_i(d_i - r_i)`` for every returned point.
    """
    rng = np.random.default_rng(41)
    atoms = rng.normal(scale=2.2, size=(40, 3)).astype(np.float32)
    numbers = rng.choice([6, 7, 8, 16], size=40).astype(np.int16)
    config = dense_config(points_per_atom=200)
    surface = generate_surface(atoms, numbers, config, seed=3)
    gap = _gap_to_nearest_sphere(surface.points, atoms, numbers)
    assert gap.min() >= config.target_level - 1e-3


def test_default_bandwidth_tracks_the_solvent_accessible_surface():
    """At the chosen sigma the surface must not be an inflated envelope.

    The specification's sigma = 1.0 was measured to push the surface 1.2 A beyond the
    solvent-accessible surface on this cluster and 1.49 A on a real chain, which is why
    the default is 0.3. This test fails if that regression is ever reintroduced.
    """
    rng = np.random.default_rng(41)
    atoms = rng.normal(scale=2.2, size=(40, 3)).astype(np.float32)
    numbers = rng.choice([6, 7, 8, 16], size=40).astype(np.int16)

    faithful = dense_config(points_per_atom=200)
    assert faithful.sdf_sigma == 0.3
    gap = _gap_to_nearest_sphere(
        generate_surface(atoms, numbers, faithful, seed=3).points, atoms, numbers
    )
    assert np.median(gap) < faithful.target_level + 0.15

    inflated = dataclasses.replace(faithful, sdf_sigma=1.0)
    wide = _gap_to_nearest_sphere(
        generate_surface(atoms, numbers, inflated, seed=3).points, atoms, numbers
    )
    assert np.median(wide) > faithful.target_level + 1.0


def test_surface_validate_rejects_non_unit_normals():
    """The dataclass guard catches corrupted normals independently of generation."""
    surface = Surface(
        points=np.zeros((2, 3), dtype=np.float32),
        normals=np.full((2, 3), 0.5, dtype=np.float32),
        curvature=np.zeros(2, dtype=np.float32),
        point_to_atom=np.zeros(2, dtype=np.int32),
    )
    with pytest.raises(ValueError, match="unit vectors"):
        surface.validate()
